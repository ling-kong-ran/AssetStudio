"""Planning nodes of the 3D graph with the real node code; only the CLI (and the image channel) are fakes."""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path

import pytest
from PIL import Image

import image_channel
from _workflow_model3d_helpers import FakeStore, answer, fortress_parts, install_cli, run_context
from core_daemon import ai_keys, component_contracts
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import agent_step, plan


@pytest.fixture
def store(tmp_path):
    return FakeStore(tmp_path)


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "in.png"
    Image.new("RGB", (300, 200), (200, 210, 220)).save(path)
    return str(path)


def ask(check, name="t"):
    return agent_step.ask_json(name, "do it", check=check)


def test_invalid_json_goes_back_with_the_reason_and_stops_after_two_repeats(store, monkeypatch):
    cli = install_cli(monkeypatch, ["not json at all", "[1, 2]", "still {nope"])
    with run_context(store):
        with pytest.raises(Problem) as err:
            ask(lambda raw: raw)
    assert len(cli.calls) == 3
    assert "refused" not in cli.calls[0]["instruction"]
    assert "Your previous answer was refused" in cli.calls[1]["instruction"]
    assert "JSON" in cli.calls[1]["instruction"]
    assert err.value.code == "AGENT_BAD_ANSWER"


def test_schema_error_is_sent_back_and_a_fixed_answer_is_accepted(store, monkeypatch):
    def check(raw):
        if "n" not in raw:
            raise ValueError("missing field n")
        return {"n": raw["n"]}

    cli = install_cli(monkeypatch, [answer({"x": 1}), answer({"n": 3})])
    with run_context(store):
        assert ask(check) == {"n": 3}
    assert "missing field n" in cli.calls[1]["instruction"]


def test_large_response_can_correct_only_a_separator_in_an_isolated_retry(store, monkeypatch, concept):
    note = 'ignored ["] , \\ 🟧' * 180
    broken = '{"notes":' + json.dumps(note) + ',"part":{"bars":[11,15 19],"angle":3}}'
    cli = install_cli(monkeypatch, [broken, answer({"gaps": {"6": ","}})])
    calls = []

    def validate(raw):
        calls.append(raw)
        return raw["part"]

    with run_context(store):
        result = agent_step.ask_json("split", "make a plan", files={"concept.png": Path(concept)}, check=validate)
    assert result == {"bars": [11, 15, 19], "angle": 3}
    assert calls == [{"notes": note, "part": result}]
    first, fix = cli.calls
    assert first["files"] == ["concept.png"] and not fix["files"]
    assert fix["syntaxOnly"] and "gap 6" in fix["instruction"] and "make a plan" not in fix["instruction"]
    assert fix["dir"] != first["dir"] and len(fix["instruction"]) < len(broken)


@pytest.mark.parametrize("change", [{"6": ",0,"}, {"98": ","}, {"6": ""}, {"4": ":[[", "6": ","}])
def test_invalid_correction_cannot_change_values_or_consume_extra_attempts(store, monkeypatch, change):
    broken = '{"notes":"' + "z" * 1200 + '","part":{"bars":[11,15 19],"angle":3}}'
    cli = install_cli(monkeypatch, [broken, answer({"gaps": change}), answer({"full": True})])
    with run_context(store):
        assert ask(lambda data: data) == {"full": True}
    first, correction, retry = cli.calls
    assert correction["syntaxOnly"] and broken in retry["instruction"]
    assert first["dir"] == retry["dir"]


def test_correction_runs_original_semantic_validation(store, monkeypatch):
    broken = '{"notes":"' + "z" * 1100 + '","part":{"bars":[11,15 19],"angle":3}}'
    cli = install_cli(monkeypatch, [broken, answer({"gaps": {"6": ","}}), answer({"approved": True})])

    def validate(raw):
        if not raw.get("approved"):
            raise ValueError("approval missing")
        return raw

    with run_context(store):
        assert ask(validate) == {"approved": True}
    assert "approval missing" in cli.calls[2]["instruction"]
    assert '"bars":[11,15,19]' in cli.calls[2]["instruction"]


def test_result_file_wins_over_the_chat_reply(store, monkeypatch):
    def writes(instruction, work_dir):
        (Path(work_dir) / "result.json").write_text(answer({"n": 7}), encoding="utf-8")
        return "done"

    install_cli(monkeypatch, [writes])
    with run_context(store):
        assert ask(lambda raw: raw) == {"n": 7}


def test_fortress_plan_with_14_part_types_and_40_placements_is_accepted(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store) as ctx:
        update = plan.split({"conceptPath": concept, "planRound": 0, "assetType": "rigid_assembly"})
    assert len(update["order"]) == 14
    assert sum(len(c["placements"]) for c in update["components"].values()) == 40
    assert update["components"]["corner_tower"]["placements"][1]["mirrorX"] is True
    assert update["components"]["ice_skirt"]["embedIn"] == ["wall"]
    assert update["components"]["antenna"]["thin"] is True
    assert update["planRound"] == 1
    first = cli.calls[0]["instruction"]
    assert first.index("COUNT") < first.index("GROUP")
    assert "2-4" not in first and "2 to 4 " not in first and "assembly" in first
    assert "concept.png" in cli.calls[0]["files"]
    assert [d["componentId"] for d in ctx.doubts] == ["wall"]


def test_inferred_sides_become_doubts_in_chinese(store, concept, monkeypatch):
    install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store) as ctx:
        plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert ctx.doubts[0]["what"] == "概念图里看不到wall的back side，是推断的，请过目"
    assert ctx.doubts[0]["nodeId"] == "split"


@pytest.mark.parametrize("limit, value", [("MAX_PART_TYPES", 14), ("MAX_PLACEMENTS", 40)])
def test_full_plan_never_calls_a_reviewer_that_cannot_add_a_part(store, concept, monkeypatch, limit, value):
    monkeypatch.setattr(plan, limit, value)
    cli = install_cli(monkeypatch, [answer(fortress_parts())])
    with run_context(store):
        update = plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert len(update["order"]) == 14 and len(cli.calls) == 1


def test_second_look_respects_both_remaining_limits(store, concept, monkeypatch):
    monkeypatch.setattr(plan, "MAX_PLACEMENTS", 41)
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store):
        plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert "new part types <= 1, new placements <= 1" in cli.calls[1]["instruction"]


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


def test_proportional_correction_does_not_repeat_coverage_review(store, concept, monkeypatch):
    revised = fortress_parts()
    revised["parts"][0]["placements"][0]["sizeYUp"][1] *= .95
    cli = install_cli(monkeypatch, [answer(revised)])
    state = _split_state(conceptPath=concept, blockout={"issues": ["wall too tall"]})
    with run_context(store):
        update = plan.split(state)
    assert len(cli.calls) == 1 and "wall too tall" in cli.calls[0]["instruction"]
    assert update["blockout"] == {} and update["camera"] == {}


def test_replan_removes_obsolete_components_and_their_artifacts(store, concept, monkeypatch):
    from core_daemon.workflow.model3d.state import merge
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    state = {"conceptPath": concept, "assetType": "rigid_assembly", "components": {"old": {"id": "old"}},
             "sheets": {"old": {"approved": True}}, "built": {"old": {"glbPath": "old.glb"}}}
    with run_context(store):
        update = plan.split(state)
    for key in ("components", "sheets", "built"):
        assert "old" not in merge(state[key], update[key])
    assert "old" not in update["redraw"] and len(cli.calls) == 2


def test_placement_evidence_drives_crop_size_contract_and_calibration():
    from core_daemon.workflow.model3d import blockout, sheets
    raw = {"id": "rod", "description": "straight rod", "details": ["flat ends"], "primitive": "cylinder",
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
    (lambda d: d["parts"].append(copy.deepcopy(d["parts"][0])), "unique"),
    (lambda d: d["parts"][1]["placements"][0].update(sizeYUp=[2, 0, 2]), "zero or negative size"),
    (lambda d: d["parts"][12].update(embedIn=["no_such_part"]), "unknown parts"),
    (lambda d: d["parts"][1]["placements"][0].update(centerYUp=[40, 1, 0]), "outside"),
    (lambda d: d["parts"][1]["placements"].append(copy.deepcopy(d["parts"][1]["placements"][0])), "placement ids"),
    (lambda d: d.update(visibleKinds=17), "counted 17"),
    (lambda d: d["parts"][0].update(cropBox=[0.5, 0.1, 0.2, 0.9]), "cropBox"),
])
def test_bad_plans_are_refused_with_the_reason(mutate, message):
    data = fortress_parts()
    mutate(data)
    with pytest.raises(ValueError, match=message):
        plan.check_split(data)


def test_too_many_parts_or_placements_are_refused():
    many = fortress_parts()
    many["visibleKinds"] = 1
    many["parts"] = [{**copy.deepcopy(many["parts"][0]), "id": f"p{i}"} for i in range(25)]
    for i, part in enumerate(many["parts"]):
        part["placements"][0]["id"] = f"pl{i}"
    with pytest.raises(ValueError, match="1 to 24"):
        plan.check_split(many)
    crowd = fortress_parts()
    crowd["parts"][13]["placements"] = [
        {**crowd["parts"][13]["placements"][0], "id": f"s{i}"} for i in range(60)
    ]
    with pytest.raises(ValueError, match="at most 80"):
        plan.check_split(crowd)


def test_a_refused_plan_is_repeated_with_the_reason(store, concept, monkeypatch):
    bad = fortress_parts()
    bad["parts"][1]["placements"][0]["sizeYUp"] = [2, 0, 2]
    cli = install_cli(monkeypatch, [answer(bad), answer(fortress_parts()), answer({"missing": []})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert len(update["order"]) == 14
    assert "zero or negative size" in cli.calls[1]["instruction"]


def test_a_part_missed_in_the_first_pass_is_added_by_the_second_look(store, concept, monkeypatch):
    first = fortress_parts()
    missed = first["parts"].pop(5)  # the antenna
    first["visibleKinds"] = 13
    cli = install_cli(monkeypatch, [answer(first), answer({"missing": [missed]})])
    with run_context(store) as ctx:
        update = plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert "antenna" in update["components"] and len(update["order"]) == 14
    assert update["order"][-1] == "antenna"
    assert "- wall:" in cli.calls[1]["instruction"] and "- antenna:" not in cli.calls[1]["instruction"]
    assert any("added 1 missed" in line for line in ctx.logs)


def test_a_second_look_that_repeats_a_listed_part_is_sent_back(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [
        answer(fortress_parts()), answer({"missing": [fortress_parts()["parts"][0]]}), answer({"missing": []}),
    ])
    with run_context(store):
        update = plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert len(update["order"]) == 14
    assert "unique" in cli.calls[2]["instruction"]


def test_replanning_hands_the_measured_deviations_to_the_model(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    state = {"conceptPath": concept, "assetType": "rigid_assembly", "planRound": 1, "order": ["wall"],
             "components": {"wall": {"placements": [{"id": "wall_1"}]}},
             "blockout": {"issues": ["wall is 30% too low"]}}
    with run_context(store):
        plan.split(state)
    assert "wall is 30% too low" in cli.calls[0]["instruction"]


def test_split_review_and_replan_route():
    state = {"order": ["a"], "components": {"a": {"label": "A", "placements": [{"id": "a1", "sizeYUp": [1, 2, 3]}], "inferred": ["top"]}}}
    with run_context(FakeStore(Path("."))):
        request = plan.review_split(state)
    assert request["kind"] == "gallery_review" and request["items"][0]["status"] == "warning"
    assert plan.route_split(state) is None
    update = plan.apply_split(state, {"action": "replan", "note": "add a gate"})
    assert update == {"planFeedback": "add a gate", "order": []}
    assert plan.route_split({**state, **update}) == "split"


def test_replanning_replaces_only_changed_drawings(store, concept, monkeypatch):
    from core_daemon.workflow.model3d.state import merge
    from core_daemon.workflow.model3d.sheets import pending_sheets

    install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})] * 2)
    with run_context(store):
        old = plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
        old["conceptPath"] = concept
        old["assetType"] = "rigid_assembly"
        old["sheets"] = {cid: {"path": f"{cid}.png", "approved": True} for cid in old["order"]}
        old["components"]["wall"]["placements"][0]["sizeYUp"][0] *= 2
        old["components"]["wall"]["cropPath"] = "expired.png"
        old["components"]["antenna"]["placements"][0]["centerYUp"][0] += 1
        update = plan.split(old)
    sheets = merge(old["sheets"], update["sheets"])
    assert pending_sheets({**old, "sheets": sheets}) == ["wall"]
    assert "wall" not in sheets and update["components"]["wall"]["cropPath"] is None


def _split_state(**extra):
    parts = plan.check_split(fortress_parts())["parts"]
    return {"components": {p["id"]: p for p in parts}, "order": [p["id"] for p in parts], "targetLength": 20.0,
            "platform": "pc", "assetType": "rigid_assembly", "sheets": {}, **extra}


def _estimate(state, triangles=1000, **extra):
    return {"category": "architecture", "reason": "big", "parts": {cid: triangles for cid in state["order"]}, **extra}


def test_budget_given_by_the_user_makes_no_ai_call(store, monkeypatch):
    cli = install_cli(monkeypatch, [])
    with run_context(store):
        update = plan.budget(_split_state(budget={"maxTriangles": 12000}))
    assert update["budget"]["maxTriangles"] == 12000 and update["budget"]["source"] == "user"
    assert cli.calls == []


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


def test_an_estimate_beyond_the_limit_is_refused():
    check = plan._check_budget({"spike": 80})
    with pytest.raises(ValueError, match="250000"):
        check({"category": "architecture", "parts": {"spike": 4000}})
    with pytest.raises(ValueError, match="spike"):
        check({"category": "architecture", "parts": {"spike": 2}})


def test_a_run_saved_before_the_split_existed_is_split_first():
    assert plan.budget.__doc__ and plan.route_budget({}) == "split"
    assert plan.route_budget({"order":["a"]}) == "wait_sheets"
    assert plan.route_budget({"master":{"assetId":"archived"}}) is None
    assert plan.review_budget({}) is None


def test_budget_confirmation_applies_the_typed_value_and_refuses_nonsense():
    state = {"budget": {"maxTriangles": 12000, "source": "agent"}}
    assert plan.apply_budget(state, {"action": "approve"}) is None
    update = plan.apply_budget(state, {"action": "approve", "formValues": {"maxTriangles": "9000"}})
    assert update["budget"] == {"maxTriangles": 9000, "source": "user"}
    with pytest.raises(Problem):
        plan.apply_budget(state, {"action": "approve", "formValues": {"maxTriangles": 10}})
    assert plan.judge_budget(state) == {"action": "approve"}


def test_triangle_budget_split_sums_to_the_total_and_passes_embed_and_thin(store, tmp_path):
    parts = plan.check_split(fortress_parts())["parts"]
    state = {
        "components": {p["id"]: p for p in parts}, "order": [p["id"] for p in parts], "targetLength": 20.0,
        "budget": {"maxTriangles": 60000, "category": "architecture"}, "platform": "pc",
        "sheets": {},
    }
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


def test_contract_without_embed_or_thin_is_unchanged_for_other_callers():
    row = {"id": "a", "placements": [], "centerYUp": [0, 1, 0], "sizeYUp": [1, 2, 1]}
    manifest = component_contracts.build_contracts_from_component_set(
        {"id": "s", "targetLength": 2.0, "components": [row], "specs": []},
        job_id="j",
        category="medium_prop",
        overall_budget=4000,
    )
    assert "embedIn" not in manifest["components"][0] and "thin" not in manifest["components"][0]


def test_queue_prioritizes_complex_prototypes_without_changing_assembly_order():
    order = ["one", "two", "three", "four"]
    state = {"order": order, "assetType": "rigid_assembly", "components": {cid: {"id": cid, "details": ["d"] * count}
             for cid, count in zip(order, [1, 2, 2, 3])}, "sheets": {"four": {"direct": True}}}
    assert [job["key"] for job in plan.part_children(state)] == ["two", "three", "one", "four"]
    assert state["order"] == ["one", "two", "three", "four"]
    assert [job["key"] for job in plan.part_children({**state, "rebuild": ["one", "two"], "buildFrom": "shape"})] == ["one", "two"]


def test_part_children_carry_contract_and_only_the_wanted_parts(store, tmp_path):
    parts = plan.check_split(fortress_parts())["parts"]
    state = {
        "components": {p["id"]: p for p in parts}, "order": [p["id"] for p in parts], "targetLength": 20.0,
        "assetType": "rigid_assembly",
        "budget": {"maxTriangles": 60000}, "platform": "pc", "sheets": {"wall": {"path": "w.png"}},
        "conceptPath": "c.png", "built": {"wall": {"assetId": "old"}},
    }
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
    assert "sourceSheetPath" not in spec["input"]["contract"]


def test_intake_saves_the_concept_and_routes_by_kind(store, tmp_path, concept):
    with run_context(store):
        update = plan.intake({"conceptPath": concept, "prompt": "fort", "assetType": "rigid_assembly"})
    assert update["inputKind"] == "concept" and Path(update["conceptPath"]).name == "concept.png"
    assert Path(update["conceptPath"]).parent != Path(concept).parent
    assert plan.route_intake({"inputKind": "concept"}) is None
    assert plan.route_intake({"inputKind": "sheet"}) is None
    assert plan.route_intake({"inputKind": "edit"}) == "wait_parts"
    assert plan.route_intake({"inputKind": "model"}) == "arc"


TEXT = {"prompt": "an ice fortress", "assetType": "rigid_assembly"}


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "task_id", lambda: "t")  # only known inside a running graph
    return Store(tmp_path / "catalog")


def nobody_draws(monkeypatch):
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: None)
    monkeypatch.setattr(plan.media.agent_cli, "resolve_cli", lambda store, cli=None: (cli or "claude", "mock"))


def test_text_without_image_makes_a_concept_with_the_image_channel(catalog, concept, monkeypatch):
    seen = image_channel.channel(monkeypatch, [concept], warning="smaller than asked")
    for _ in (1, 2):  # the process ended before the step was recorded: the picture is not paid for twice
        with run_context(catalog, receipts=True) as ctx:
            update = plan.intake(TEXT)
        assert update["inputKind"] == "text" and Image.open(update["conceptPath"]).size == (300, 200)
        assert len(seen) == 1 and "ice fortress" in seen[0][1]
        assert [d["what"] for d in ctx.doubts] == (["smaller than asked"] if _ == 1 else [])


def test_a_concept_request_without_an_answer_is_only_repeated_after_asking(catalog, concept, monkeypatch):
    seen, asked = image_channel.channel(monkeypatch, [TimeoutError("late"), concept]), []
    monkeypatch.setattr(gates, "ask_person", lambda request: asked.append(request) or {"action": "approve"})
    with run_context(catalog, receipts=True):
        with pytest.raises(TimeoutError):
            plan.intake(TEXT)
        assert not asked
        assert Path(plan.intake(TEXT)["conceptPath"]).is_file()
    assert len(seen) == 2 and [q["title"] for q in asked] == ["上次出图中断"] and "概念图" in asked[0]["summary"]


def test_text_without_image_channel_fails_readably_when_unattended(catalog, monkeypatch):
    nobody_draws(monkeypatch)
    with run_context(catalog, mode="auto", receipts=True):
        with pytest.raises(Problem) as err:
            plan.intake(TEXT)
    assert err.value.code == "WORKFLOW_NO_CONCEPT" and "生图渠道" in str(err.value)


# ---------------------------------------------------------------- sheet input


def four_view_sheet(path):
    image = Image.new("RGB", (400, 400), (255, 255, 255))
    for box, colour in (((20, 20, 180, 180), (200, 30, 30)), ((220, 20, 380, 180), (30, 200, 30)),
                        ((20, 220, 180, 380), (30, 30, 200)), ((220, 220, 380, 380), (200, 200, 30))):
        image.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), colour), box[:2])
    image.save(path)
    return str(path)


def test_a_sheet_without_a_concept_takes_its_3_4_view_as_the_concept(store, tmp_path):
    sheet = four_view_sheet(tmp_path / "sheet.png")
    with run_context(store):
        update = plan.intake({"sheetPath": sheet, "inputKind": "sheet", "assetType": "rigid_assembly"})
    concept = Image.open(update["conceptPath"]).convert("RGB")
    assert concept.size[0] < 400 and concept.getpixel((concept.width // 2, concept.height // 2)) == (200, 30, 30)
    assert Path(update["sheetPath"]).name == "sheet_input.png" and update["inputKind"] == "sheet"


# ---------------------------------------------------------------- the person's note and the AI's notes


def test_the_ai_s_own_notes_are_never_shown_as_the_person_s_words(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})] * 2)
    state = {"conceptPath": concept, "assetType": "rigid_assembly", "planRound": 1, "planNotes": "AI: walls look tall", "order": ["wall"],
             "components": {"wall": {"placements": []}}, "blockout": {"issues": ["wall too low"]}}
    with run_context(store):
        update = plan.split(state)
    assert "The person asked" not in cli.calls[0]["instruction"] and "walls look tall" not in cli.calls[0]["instruction"]
    assert update["planNotes"] == "ice fortress" and update["planFeedback"] is None
    asked = {**state, "planFeedback": "add a gate"}
    with run_context(store):
        plan.split(asked)
    assert "The person asked: add a gate" in cli.calls[2]["instruction"]


def test_a_replan_note_goes_to_plan_feedback():
    update = plan.apply_split({"order": ["a"]}, {"action": "replan", "note": "add a gate"})
    assert update == {"planFeedback": "add a gate", "order": []}


# ---------------------------------------------------------------- failed rebuilds


def children_returning(monkeypatch, results):
    monkeypatch.setattr(gates, "wait_children", lambda specs: results)


GOOD = {"glbPath": "good.glb", "sha256": "a", "checks": {"ok": True}}


def test_a_failed_rebuild_keeps_the_good_part_and_says_so(store, monkeypatch):
    children_returning(monkeypatch, [{"key": "wall", "status": "failed", "error": "boom"}])
    state = {"assetType": "rigid_assembly", "built": {"wall": GOOD}, "components": {"wall": {"id": "wall"}},
             "order": ["wall"], "rebuild": ["wall"], "buildFrom": "shape"}
    with run_context(store) as ctx:
        update = plan.wait_parts(state)
    assert update["built"] == {} and ctx.doubts[0]["what"] == "这个零件重做失败，保留了上一版：boom"
    assert update["rebuild"] == []


def test_only_a_part_that_already_has_a_version_may_fail(store, monkeypatch):
    state = {"assetType": "rigid_assembly", "components": {"wall": {"id": "wall"}, "gate": {"id": "gate"}},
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
        update = plan.wait_parts({"assetType": "rigid_assembly", "built": {"wall": GOOD},
                                  "components": {"wall": {"id": "wall"}}, "order": ["wall"]})
    assert update["built"] == {} and "the UVs overlap" in ctx.doubts[0]["what"]


def test_the_change_a_person_asked_for_is_never_replaced_by_the_old_part(store, monkeypatch):
    """It is delivered with its faults in sight, like a first build that ran out of reworks."""
    from core_daemon.workflow.model3d import assemble

    made = {"glbPath": "changed.glb", "attempts": 3, "checks": {"ok": False, "issues": ["the UVs overlap"]}}
    children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
    monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **k: pytest.fail("a first build is not measured against an old one"))
    edit = {"assetType": "rigid_assembly", "inputKind": "edit", "built": {"wall": GOOD}, "rebuild": ["wall"],
            "components": {"wall": {"id": "wall"}}, "order": ["wall"], "buildFrom": "shape"}
    with run_context(store) as ctx:
        assert plan.wait_parts(edit)["built"] == {"wall": made} and not ctx.doubts
        monkeypatch.undo()
        children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
        monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **k: {"ok": True, "conflicts": []})
        assert plan.wait_parts({**edit, "reviewRound": 1})["built"] == {} and ctx.doubts, "a rework by the review has to be better"


@pytest.mark.parametrize("kind", ["edit", "concept"])
@pytest.mark.parametrize("asked_by", ["in_app", "autopilot"])
def test_a_change_asked_for_at_the_review_of_the_model_is_never_replaced_either(store, monkeypatch, kind, asked_by):
    from core_daemon.workflow.model3d import assemble

    made = {"glbPath": "thick.glb", "attempts": 3, "checks": {"ok": False, "issues": ["the UVs overlap"]}}
    monkeypatch.setattr(assemble, "dry_run_rework", lambda *a, **k: {"ok": True, "conflicts": []})
    state = {"assetType": "rigid_assembly", "inputKind": kind, "built": {"wall": GOOD}, "order": ["wall"], "reviewRound": 1,
             "components": {"wall": {"id": "wall"}}, "verdict": {"score": 8, "accept": True, "issues": [], "missing": []}}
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
    from core_daemon.workflow.model3d import assemble

    found = [] if not conflict else [{"member": "wall"}]
    monkeypatch.setattr(assemble, "dry_run_rework", lambda state, candidate_built=None, changed_ids=(): {
        "ok": not (candidate_built and found and changed_ids), "conflicts": found if candidate_built else []})
    made = {"glbPath": "taken.glb", "attempts": 2, "accepted": True, "checks": {"ok": conflict, "issues": ["thin"]}}
    children_returning(monkeypatch, [{"key": "wall", "status": "completed", "output": made}])
    with run_context(store):
        update = plan.wait_parts({"assetType": "rigid_assembly", "built": {"wall": GOOD}, "rebuild": ["wall"], "reviewRound": 1,
                                  "components": {"wall": {"id": "wall"}}, "order": ["wall"], "buildFrom": "shape"})
    assert update["built"] == {"wall": made}


# ---------------------------------------------------------------- the user's CLI reaches the children


def test_the_chosen_cli_is_passed_to_part_children():
    state = {"components": {"a": {"id": "a"}}, "order": ["a"], "cli": "codex", "assetType": "rigid_assembly"}
    assert plan.part_children(state)[0]["input"]["cli"] == "codex"


# ---------------------------------------------------------------- joints


def with_joint(joint):
    data = fortress_parts()
    data["parts"][3]["joint"] = joint  # command_tower
    return data


def test_a_moving_part_declares_a_joint_that_reaches_the_contract(store):
    joint = {"parent": "wall", "type": "hinge", "axis": "Y", "range": [-90, 90], "origin": [0, 3, 0]}
    parts = plan.check_split(with_joint(joint))["parts"]
    assert parts[3]["joint"] == joint and "joint" not in parts[0]
    state = {"components": {p["id"]: p for p in parts}, "order": [p["id"] for p in parts], "targetLength": 20.0,
             "budget": {"maxTriangles": 60000}, "platform": "pc", "sheets": {}}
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
        plan.check_split(with_joint(joint))


def test_the_split_prompt_asks_for_joints(store, concept, monkeypatch):
    cli = install_cli(monkeypatch, [answer(fortress_parts()), answer({"missing": []})])
    with run_context(store):
        plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert '"joint"' in cli.calls[0]["instruction"] and "hinge" in cli.calls[0]["instruction"]


# ---------------------------------------------------------------- Chinese problem texts


def test_problems_that_become_the_run_error_are_chinese(store, monkeypatch):
    cli = install_cli(monkeypatch, ["nope"] * 3)
    with run_context(store):
        with pytest.raises(Problem) as err:
            ask(lambda raw: raw, name="split")
    assert "无法使用的答案" in str(err.value) and "3" in str(err.value)
    assert "Your previous answer was refused" in cli.calls[1]["instruction"]


def test_missing_model_files_are_reported_in_chinese(store, monkeypatch):
    monkeypatch.setattr(agent_step, "run_cli", lambda *a, **k: "done")
    with run_context(store):
        with pytest.raises(Problem) as err:
            agent_step.build_glb("shape", "build it")
    assert "没有留下建好的模型文件" in str(err.value)


# ---------------------------------------------------------------- edit: the rest of the model stays


class EditStore(FakeStore):
    def __init__(self, root, glb):
        super().__init__(root)
        self.glb = glb

    def asset(self, ident):
        if ident != "a1":
            raise Problem(404, "x")
        return {"id": ident}

    def asset_path(self, ident):
        return self.glb


@pytest.fixture
def model_glb(tmp_path):
    from test_engine_lods import _box

    out = tmp_path / "model.glb"
    _box(out, steps=4)
    return out


def test_edit_splits_a_plain_model_by_its_named_nodes_and_keeps_the_rest(tmp_path, model_glb, monkeypatch):
    store = EditStore(tmp_path, model_glb)
    cli = install_cli(monkeypatch, [answer({"buildFrom": "mat"})])
    names = sorted(plan.split_model_nodes(model_glb, tmp_path / "parts")["components"])
    assert len(names) >= 2
    chosen = names[0]
    with run_context(store):
        update = plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1", "parts": [chosen], "prompt": "make it red"})
    assert sorted(update["components"]) == names and update["order"] == names
    assert update["rebuild"] == [chosen] and update["buildFeedback"] == {chosen: "make it red"}
    assert update["buildFrom"] == "mat" and "make it red" in cli.calls[0]["instruction"]
    for cid in names:
        part = update["built"][cid]
        assert Path(part["glbPath"]).is_file()
        place = update["components"][cid]["placements"][0]
        assert min(place["sizeYUp"]) > 0 and len(update["components"][cid]["placements"]) == 1
    assert update["targetLength"] > 0
    specs = plan.part_children({**update, "assetType": "rigid_assembly"})
    assert [s["key"] for s in specs] == [chosen] and specs[0]["input"]["previous"]["glbPath"] == update["built"][chosen]["glbPath"]
    assert plan.route_intake({"inputKind": "edit"}) == "wait_parts"


def test_edit_with_a_given_build_start_asks_nobody(tmp_path, model_glb, monkeypatch):
    store = EditStore(tmp_path, model_glb)
    cli = install_cli(monkeypatch, [])
    chosen = sorted(plan.split_model_nodes(model_glb, tmp_path / "p")["components"])[0]
    with run_context(store):
        update = plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1",
                              "parts": [chosen], "buildFrom": "shape", "prompt": "widen rim"})
    assert update["buildFrom"] == "shape" and cli.calls == []
    assert update["buildFeedback"][chosen] == "widen rim"

    # Missing prompt is refused rather than substituting placeholder prose.
    with run_context(store):
        with pytest.raises(Problem):
            plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1",
                         "parts": [chosen], "buildFrom": "shape"})


def test_edit_with_unknown_part_names_is_refused_naming_them(tmp_path, model_glb, monkeypatch):
    store = EditStore(tmp_path, model_glb)
    install_cli(monkeypatch, [])
    with run_context(store):
        with pytest.raises(Problem) as err:
            plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1",
                         "parts": ["nonesuch", "ghost"], "buildFrom": "mat", "prompt": "repaint"})
    assert err.value.status == 422 and "nonesuch" in str(err.value) and "ghost" in str(err.value)


def test_edit_takes_the_final_state_of_the_run_that_made_the_asset(tmp_path, model_glb, monkeypatch):
    glb = tmp_path / "part.glb"
    glb.write_bytes(model_glb.read_bytes())
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    saved = {"components": {"gate": {"id": "gate", "label": "Gate", "placements": []}}, "order": ["gate"],
             "built": {"gate": {"glbPath": str(glb)}}, "sheets": {"gate": {"path": "s.png"}},
             "manifestPath": str(manifest), "targetLength": 4.0, "budget": {"maxTriangles": 9000}}

    class Records:
        def runs(self, **kwargs):
            return [{"run_id": "r0", "final_asset_id": "other"}, {"run_id": "r1", "final_asset_id": "a1"}]

    class Saver:
        def get_tuple(self, config):
            assert config["configurable"]["thread_id"] == "r1"
            return types.SimpleNamespace(checkpoint={"channel_values": saved})

    monkeypatch.setattr(plan.checkpointer, "open_saver", lambda store: Saver())
    store = EditStore(tmp_path, model_glb)
    # Matching by display label instead of exact component ID is rejected.
    with run_context(store) as ctx:
        ctx.records = Records()
        with pytest.raises(Problem):
            plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1",
                         "parts": ["Gate"], "buildFrom": "mat", "prompt": "dark bronze"})
    with run_context(store) as ctx:
        ctx.records = Records()
        update = plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1",
                              "parts": ["gate"], "buildFrom": "mat", "prompt": "dark bronze"})
    assert update["order"] == ["gate"] and update["rebuild"] == ["gate"] and update["manifestPath"] == str(manifest)
    assert update["sheets"] == saved["sheets"] and update["budget"] == {"maxTriangles": 9000}
    glb.unlink()
    with run_context(store) as ctx:
        ctx.records = Records()
        again = plan.intake({"inputKind": "edit", "assetType": "rigid_assembly", "sourceAssetId": "a1",
                             "parts": [], "buildFrom": "mat", "prompt": "dark bronze"})
    assert again["order"] != ["gate"]


# ---------------------------------------------------------------- the review cards as the UI reads them


def test_budget_card_has_a_field_list():
    request = plan.review_budget({"order": ["a"], "budget": {"maxTriangles": 12000, "reason": "big"}})
    assert request["data"]["fields"] == [
        {"id": "maxTriangles", "label": "面数上限", "type": "number", "value": 12000, "unit": "面"}]
    assert plan.apply_budget({"budget": {}}, {"action": "approve", "formValues": {"maxTriangles": 9000}})["budget"][
        "maxTriangles"] == 9000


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
        assert Image.open(plan.intake(TEXT)["conceptPath"]).size == (300, 200)
    assert asked[0]["data"]["fields"] == [{"id": "conceptPath", "label": "概念图文件", "type": "path", "value": ""}]
    assert len(asked) == 4 and "gone.png" in asked[2]["summary"] and "PNG" in asked[3]["summary"]


def test_split_card_carries_size_qty_warnings_and_the_concept(store, tmp_path):
    inside = tmp_path / "workflow_runs" / "run1" / "concept.png"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"x")
    parts = plan.check_split(fortress_parts())["parts"]
    state = {"components": {p["id"]: p for p in parts}, "order": [p["id"] for p in parts], "conceptPath": str(inside)}
    with run_context(store):
        request = plan.review_split(state)
        outside = plan.review_split({**state, "conceptPath": str(tmp_path / "other.png")})
    wall = request["items"][0]
    assert wall["id"] == "wall" and wall["meta"]["size"] == "14.0 × 3.0 × 14.0 m" and wall["meta"]["qty"] == 1
    assert wall["meta"]["warnings"] == ["概念图里看不到back side，是推断的"] and wall["status"] == "warning"
    assert request["items"][1]["meta"]["qty"] == 4
    assert request["data"]["referenceUrl"] == "concept.png"
    assert outside["data"]["referenceUrl"] == str((tmp_path / "other.png").resolve())


class _Kept:
    """The run's once records, in memory."""

    def __init__(self):
        self.rows = {}

    def once_get(self, run_id, key):
        return self.rows.get((run_id, key))

    def once_done(self, run_id, key, value):
        self.rows[(run_id, key)] = {"state": "done", "value": json.loads(json.dumps(value))}


def _bad_extra(pid):
    return {"id": pid, "label": pid, "description": "a small fin", "details": ["fin"], "inferred": "back",
            "placements": [{"centerYUp": [0, 1, 0], "sizeYUp": [0.2, 0.2, 0.2]}]}


def test_a_retry_after_a_failed_second_look_reuses_the_accepted_inventory(store, concept, monkeypatch, tmp_path):
    first = fortress_parts()
    first["parts"].pop(5)
    first["visibleKinds"] = 13
    kept = _Kept()
    bad = answer({"missing": [_bad_extra("fin")]})
    cli = install_cli(monkeypatch, [answer(first), bad, bad, bad])
    with run_context(store) as ctx:
        ctx.records = kept
        with pytest.raises(Problem):
            plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert len(cli.calls) == 4
    # The recovered node asks only the second look again.
    cli = install_cli(monkeypatch, [answer({"missing": []})])
    with run_context(store) as ctx:
        ctx.records = kept
        update = plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    assert len(update["order"]) == 13 and len(cli.calls) == 1
    assert "Look again" in cli.calls[0]["instruction"]
    assert any("reusing" in line for line in ctx.logs)
    # Another plan round or another concept image is a new request.
    other = tmp_path / "other.png"
    Image.new("RGB", (300, 200), (90, 60, 30)).save(other)
    for state in ({"conceptPath": concept, "planRound": 1, "assetType": "rigid_assembly"},
                  {"conceptPath": str(other), "assetType": "rigid_assembly"}):
        cli = install_cli(monkeypatch, [answer(first), answer({"missing": []})])
        with run_context(store) as ctx:
            ctx.records = kept
            plan.split(state)
        assert len(cli.calls) == 2 and "Look again" not in cli.calls[0]["instruction"]


def test_every_refused_part_is_reported_with_the_answer_written_to_result_json(store, concept, monkeypatch):
    first = fortress_parts()
    first["parts"].pop(5)
    first["visibleKinds"] = 13
    rejected = {"missing": [_bad_extra("fin"), {**_bad_extra("vane"), "inferred": [],
                                                  "joint": {"parent": "wall", "type": "ball", "axis": "Y"}}]}

    def to_file(instruction, work_dir):
        (work_dir / "result.json").write_text(json.dumps(rejected), encoding="utf-8")
        return "Done, the answer is in result.json."

    cli = install_cli(monkeypatch, [answer(first), to_file, answer({"missing": []})])
    with run_context(store):
        plan.split({"conceptPath": concept, "assetType": "rigid_assembly"})
    retry = cli.calls[2]["instruction"]
    assert "inferred of 'fin'" in retry and "joint of 'vane'" in retry
    assert '"type": "ball"' in retry and "Done, the answer" not in retry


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


@pytest.mark.parametrize("prompt", ["a leafy fern", "NOT a plant: a rigid steel gate", "an elf, then a tree"])
def test_a_given_structural_type_is_kept_whatever_the_planner_or_the_wording_says(store, concept, monkeypatch, prompt):
    cli = install_cli(monkeypatch, [answer({**fortress_parts(), "assetType": "cutout_foliage"}), answer({"missing": []})])
    with run_context(store):
        update = plan.split({"conceptPath": concept, "planRound": 0, "prompt": prompt, "assetType": "rigid_assembly"})
    assert update["assetType"] == "rigid_assembly"
    assert plan.ASSET_TYPE_CHOICE not in cli.calls[0]["instruction"]


class _LineageStore(FakeStore):
    def __init__(self, root, rows):
        super().__init__(root)
        self.rows = rows

    def asset(self, ident):
        return {"id": ident}

    def history(self, ident):
        return self.rows


@pytest.mark.parametrize("rows,expected", [
    ([{"operation": {"kind": "deliver_package", "deliverySpec": {"assetType": "organic_character"}}}], "organic_character"),
    ([{"operation": {"kind": "import"}},
      {"operation": {"kind": "highpoly_master", "assetType": "cutout_foliage"}}], "cutout_foliage"),
    # Nearest revision first: the asset's own delivery wins over an older master.
    ([{"operation": {"kind": "deliver_package", "deliverySpec": {"assetType": "rigid_assembly"}}},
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
        out = plan.intake({"inputKind": "model", "sourceAssetId": "glb-a", "assetType": "rigid_assembly"})
    assert out["assetType"] == "rigid_assembly"
