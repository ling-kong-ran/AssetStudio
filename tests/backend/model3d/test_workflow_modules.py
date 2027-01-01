"""Coarse scheduling, independent pivot preservation and local operation edits."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import image_channel
from _workflow_model3d_helpers import (FakeStore, allow_kinds, answered, apertured_mesh, assert_shown, fake_sheet_png,
                                      given_pictures, install_cli, measured_drawings, run_context, sheet_observations)
from PIL import Image

from core_daemon import ai, projects
from core_daemon.ai import Repair, programs
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.solid_surfaces import validate_palette
from core_daemon.store import Store
from core_daemon.workflow import gates
from core_daemon.workflow.graphs import model_3d
from core_daemon.workflow.model3d import assemble, assembly_review, blockout, module_lods, module_plan, plan, sheets
from core_daemon.workflow.model3d import module_build as worker
from core_daemon.workflow.model3d.deliver_steps import _measure_glb_mesh_stats
from core_daemon.workflow.model3d.state import merge


def test_sparse_reference_outline_keeps_notches_and_voids(monkeypatch):
    mask = np.zeros((100, 200), bool)
    mask[10:90, 20:180] = True
    mask[10:43, 80:120] = mask[50:75, 50:80] = False
    mask[46:48, 155:157] = False
    monkeypatch.setattr(blockout, "concept_mask", lambda im: (mask, None))
    image = Image.new("RGB", (800, 400))
    result = module_plan.reference_outline(image)
    assert 7 <= len(result["rim"]) <= 48
    assert any(0.39 <= x <= 0.41 and 0.42 <= y <= 0.44 for x, y in result["rim"])
    assert len(result["openings"]) == 1
    assert "notches" in module_plan.lead_request(6, 6, None, result)
    mask[:, 90:110] = False
    assert module_plan.reference_outline(image) is None
    assert module_plan.reference_outline(Image.new("RGB", (40, 40))) is None


# These plans are made after the samples were put on the surfaces, so they give the appearance themselves.
STUDIED = {"palette": {}, "sources": {}, "versions": {}}
HARD = {"formType": "hard_surface", "drawingMethod": "picture"}


def _plan():
    return {
        "title": "Relay",
        "category": "large_prop",
        "includeColliders": False,
        "targetLength": 8,
        "style": "satin alloy, brushed metal edges",
        "palette": {"skin": ["#65718b", 0.54, 0.32, {}], "edge": ["8c9499", 0.25, 0.82, {}]},
        "modules": {
            "housing": {
                "title": "Enclosure",
                "members": [
                    [
                        "case",
                        "Case",
                        "Raised cabinet",
                        ["frame"],
                        "skin edge",
                        [[0, 1, 0, 4, 2, 2, 0, [0.1, 0.2, 0.8, 0.8]]],
                        dict(HARD),
                    ],
                    [
                        "cover",
                        "Top cover",
                        "Hinged on back",
                        ["lid"],
                        "skin",
                        [[0, 2.1, 0, 3.9, 0.2, 1.9, 0, [0.2, 0.08, 0.8, 0.21]]],
                        {
                            **HARD,
                            "joint": {
                                "parent": "case",
                                "type": "hinge",
                                "axis": "X",
                                "range": [-90, 0],
                                "origin": [0, 2, -0.95],
                            }
                        },
                    ],
                ],
            },
            **{
                f"section_{i}": {
                    "title": f"Section {i}",
                    "members": [
                        [f"motor_{i}", "Assembly", "Drive", ["coupler"], "skin", [[i - 1, 1, -2, 1, 2, 1, 0]], dict(HARD)]
                    ],
                }
                for i in range(3)
            },
        },
    }


def _flat():
    plan = _plan()
    modules = plan.pop("modules")
    plan["groups"] = {k: v["title"] for k, v in modules.items()}
    plan["layout"] = {}
    for gid, group in modules.items():
        for pid, label, form, details, finish, poses, *opts in group["members"]:
            plan["layout"][pid] = {
                "group": gid, "label": label, "form": form, "details": details, "finish": finish,
                "poses": [[*p[:7], 0, 0, *(p[7] if len(p) > 7 else [])] for p in poses],
                **(opts[0] if opts else {}),
            }
    return plan


def test_complete_object_can_use_one_member_with_multiple_finishes(tmp_path, monkeypatch):
    image = tmp_path / "concept.png"
    Image.new("RGB", (80, 80)).save(image)
    raw = _flat()
    whole = raw["layout"]["case"]
    whole.update(finish="skin edge", details=["body", "rim"])
    raw.update(groups={"housing": "Body"}, layout={"all": whole})
    cli = install_cli(monkeypatch, [json.dumps(raw)])
    with run_context(FakeStore(tmp_path)):
        result = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, 6, True)
    assert len(cli.calls) == 1
    part, = result["parts"]
    assert part["id"] == "all" and part["material"] == "skin edge" and part["details"] == ["body", "rim"]
    assert part["drawingMethod"] == whole["drawingMethod"]


def test_independent_members_need_no_group_declaration_and_cannot_bind_by_id():
    raw = _flat()
    raw.pop("groups")
    for entry in raw["layout"].values():
        entry.pop("group")
    data, design = module_plan.expand(module_plan.grouped(raw))
    assert design["titles"] == {key: row["label"] for key, row in raw["layout"].items()}
    assert all(p["assembly"] == p["id"] for p in plan.check_split(data, 6)["parts"])
    raw["layout"]["case"]["jointDesign"] = True
    with pytest.raises(ValueError, match="explicit group"):
        module_plan.grouped(raw)
    raw["layout"]["case"]["group"] = "motor_0"
    with pytest.raises(ValueError, match="explicit group"):
        module_plan.grouped(raw)


def test_plan_observations_run_independently_and_single_slot_is_equivalent(tmp_path, monkeypatch):
    from threading import Barrier
    from core_daemon.workflow.model3d import camera_lines

    image = tmp_path / "plan.png"
    Image.new("RGB", (80, 64)).save(image)
    serial = plan._planning_evidence(image, 1)
    rendezvous = Barrier(2, timeout=10)

    def measured(original):
        def read(im):
            rendezvous.wait()
            return original(im)
        return read

    monkeypatch.setattr(camera_lines, "camera_prior", measured(camera_lines.camera_prior))
    monkeypatch.setattr(module_plan, "reference_outline", measured(module_plan.reference_outline))
    assert plan._planning_evidence(image, 2) == serial


def test_flat_layout_preserves_inventory_boxes_and_motion():
    raw = _flat()
    data, design = module_plan.expand(module_plan.grouped(raw))
    assert plan.check_split(data, 6) == plan.check_split(module_plan.expand(_plan())[0], 6)
    assert design["titles"] == raw["groups"]
    pose = raw["layout"]["motor_0"]["poses"][0]
    pose[6:] = [32, -18, 5]
    data, _ = module_plan.expand(module_plan.grouped(raw))
    p = plan.check_split(data, 6)["parts"][2]["placements"][0]
    assert [p["rotationYDeg"], p["rotationXDeg"], p["rotationZDeg"]] == [32, -18, 5]
    assert "imageBox" not in p
    raw["layout"]["motor_0"]["jointParent"] = "case"
    with pytest.raises(ValueError, match="unrecognized"):
        module_plan.grouped(raw)


def test_split_recovers_record_locally_and_rechecks_every_member(tmp_path, monkeypatch):
    image = tmp_path / "ref.png"
    Image.new("RGB", (80, 80)).save(image)
    raw = _flat()
    raw["layout"]["case"]["form"] = 'Cabinet "]}," end'
    # Drop a pose-list close before the joint field. The parser only
    # detects it when it reaches the colon after the next key.
    original = module_plan.compact(raw)
    marker = ']],"formType":"hard_surface","drawingMethod":"picture","joint":'
    broken = original.replace(marker, marker[1:])
    assert original != broken
    cli = install_cli(monkeypatch, [broken])
    with run_context(FakeStore(tmp_path)):
        recovered = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, 6, True)
    assert recovered["parts"] == plan.check_split(module_plan.expand(module_plan.grouped(raw))[0], 6)["parts"]
    assert len(cli.calls) == 1


@pytest.mark.parametrize("member, drawable, in_modules", [
    pytest.param({}, True, True, id="constructed"),
    pytest.param({"formType": "organic"}, True, False, id="sculpted"),
    # No website can build it without a picture, and nobody can draw one: there is nothing to choose for it.
    pytest.param({"formType": "organic"}, False, True, id="sculpted-but-nobody-draws"),
    pytest.param({"backend": "meshy"}, True, False, id="named-in-the-request"),
    pytest.param({"backend": "blender"}, False, False, id="named-in-the-request-and-nobody-draws"),
])
def test_modules_hold_only_what_their_workers_can_make(tmp_path, monkeypatch, member, drawable, in_modules):
    image = tmp_path / "ref.png"
    Image.new("RGB", (80, 80)).save(image)
    raw = _plan()
    raw["modules"]["housing"]["members"][1][6].update(member)
    install_cli(monkeypatch, [json.dumps(raw)])
    with run_context(FakeStore(tmp_path)):
        result = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, 6, drawable)
    assert ("modulePlan" in result, "parts" in result) == (in_modules, in_modules)


def test_split_retries_only_refused_members_and_preserves_layout(tmp_path, monkeypatch):
    image = tmp_path / "ref.png"
    Image.new("RGB", (80, 80), (120, 110, 160)).save(image)
    raw = _plan()
    src = raw["modules"]["housing"]["members"]
    src[0][4] = "nonexistent"
    src[1][6]["joint"]["parent"] = "ghost"
    fixed = _plan()["modules"]["housing"]["members"]
    cli = install_cli(monkeypatch, [
        json.dumps(raw), json.dumps({"replacements": {row[0]: row for row in fixed}})
    ])
    with run_context(FakeStore(tmp_path)):
        result = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, 6, True)
    assert result["parts"] == plan.check_split(module_plan.expand(_plan())[0], 6)["parts"]
    assert len(cli.calls) == 2
    retry = cli.calls[1]["instruction"]
    assert 'nonexistent' in retry and 'ghost' in retry and 'replacements' in retry
    assert 'satin alloy' not in retry and 'targetLength' in retry


def test_split_repairs_invalid_finish_without_repeating_the_layout(tmp_path, monkeypatch):
    image = tmp_path / "ref.png"
    Image.new("RGB", (80, 80)).save(image)
    raw = _flat()
    raw["palette"]["edge"][1] = 12
    fixed = {"palette": {"edge": _plan()["palette"]["edge"]}}
    cli = install_cli(monkeypatch, [json.dumps(raw), json.dumps(fixed)])
    with run_context(FakeStore(tmp_path)):
        result = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, 6, True)
    assert len(cli.calls) == 2
    retry = cli.calls[1]["instruction"]
    assert "8c9499" in retry and "65718b" not in retry and "Raised cabinet" not in retry
    assert result["modulePlan"]["palette"] == module_plan.expand(_plan())[1]["palette"]
    assert result["parts"] == plan.check_split(module_plan.expand(_plan())[0], 6)["parts"]
    retry = module_plan.repair_rows(module_plan.grouped(raw), module_plan.expand, "invalid")
    for other in (None, {"palette": {}}, {"palette": _plan()["palette"]}, {**fixed, "modules": {}},
                  {"palette": {"edge": ["bad", 20, 0]}}):
        with pytest.raises(ValueError):
            retry.check(other)
    assert raw["palette"]["edge"][1] == 12


@pytest.mark.parametrize("field,bad,good", [
    ("edge", [-0.3, -0.1, 0.2], [0.3, -0.1, 0.2]),
    ("micro", [0.6, 0.3], [0.6, 0.3, 0.4]),
    ("clearcoat", [True, 0.3], [0.1, 0.3]),
])
def test_split_repairs_only_bad_surface_vectors_and_preserves_the_physics_decision(
        tmp_path, monkeypatch, field, bad, good):
    image = tmp_path / "reference.png"
    Image.new("RGB", (90, 74)).save(image)
    raw = _flat()
    raw["includeColliders"] = False
    raw["palette"]["edge"] = ["8c9499", 0.3, 0.6, {field: bad, "seed": 71}]
    fixed = {"vectors": {"edge": {field: good}}}
    cli = install_cli(monkeypatch, [json.dumps(raw), json.dumps(fixed)])
    with run_context(FakeStore(tmp_path)):
        result = plan._module_split({"assetType": "rigid_assembly"},
                                    {"concept.png": image}, 6, True)
    assert len(cli.calls) == 2 and result["includeColliders"] is False
    instruction = cli.calls[1]["instruction"]
    assert "vectors" in instruction and "8c9499" not in instruction and "Raised cabinet" not in instruction
    assert result["modulePlan"]["palette"]["edge"][:4] == ["8c9499", 0.3, 0.6, {field: good, "seed": 71}]
    retry = module_plan.repair_rows(module_plan.grouped(raw), module_plan.expand, "invalid vector")
    for unexpected in ({"vectors": {}}, {"vectors": {"edge": {"seed": 33}}}, {**fixed, "includeColliders": True}):
        with pytest.raises(ValueError):
            retry.check(unexpected)
    assert raw["palette"]["edge"][3][field] == bad


def test_split_repair_keeps_valid_members_even_when_a_majority_need_fixes():
    raw = _plan()
    fixed = {}
    for i in range(3):
        rows = raw["modules"][f"section_{i}"]["members"]
        fixed[rows[0][0]] = rows[0]
        rows[0] = [*rows[0][:4], "undeclared", *rows[0][5:]]
    retry = module_plan.repair_rows(raw, module_plan.expand, "missing finish")
    assert retry.check({"replacements": fixed}) == module_plan.expand(_plan())
    assert "Raised cabinet" not in retry.instruction


def test_split_partial_correction_is_id_bound_and_validates_the_combination():
    raw = _plan()
    rows = raw["modules"]["housing"]["members"]
    rows[1][5][0][0] = 900
    def verify(answer):
        return plan.check_split(module_plan.expand(answer)[0], 6)
    retry = module_plan.repair_rows(raw, verify, "bounds")
    assert retry is not None
    fixed = _plan()["modules"]["housing"]["members"][1]
    for reply in (
        {"replacements": {"case": fixed}}, {"replacements": {"cover": rows[0]}},
        {"replacements": {"cover": fixed}, "modules": {}},
        {"replacements": {"cover": rows[1]}},
    ):
        with pytest.raises(ValueError):
            retry.check(reply)
    assert retry.check({"replacements": {"cover": fixed}}) == verify(_plan())
    assert rows[1][5][0][0] == 900
    rows[1][0] = "Case"
    assert module_plan.repair_rows(raw, verify, "duplicate") is None
    assert module_plan.repair_rows(_plan(), verify, "global") is None


def _reviewed_drawings(state, tmp_path):
    given = {}
    source = plan._file_sha(Path(state["conceptPath"]))
    for job in sheets.sheet_children(state):
        comp = job["input"]["component"]
        path = tmp_path / f"sheet_{comp['id']}.png"
        path.write_bytes(fake_sheet_png(sheets.size_of(comp)))
        given[comp["id"]] = {"path": str(path), "componentId": comp["id"], "binding": sheets.binding(comp, source),
                             "sha256": plan._file_sha(path), "check": {"ok": True}, "verdict": sheet_observations(comp),
                             "approved": True, "verified": True}
    state["sheets"] = given
    assert sheets.pending_sheets(state) == []


def _jobs(tmp_path, monkeypatch):
    concept = tmp_path / "concept.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(concept)
    state = {"inputKind": "concept", "surfaceStudy": STUDIED, "assetType": "rigid_assembly", "conceptPath": str(concept)}
    planner = install_cli(monkeypatch, [json.dumps(_plan()), json.dumps({"details": {}, "missing": {}})])
    with run_context(FakeStore(tmp_path)):
        state.update(plan.split(state))
        _reviewed_drawings(state, tmp_path)
        delta = plan.contract(state)
        delta["components"] = merge(state["components"], delta["components"])
        state.update(delta)
        jobs = plan.part_children(state)
    assert len(jobs) == 4 and all(j["graph"] == "module" for j in jobs)
    assert len(planner.calls) == 2 and state["name"] == "Relay"
    assert all(s["verified"] and s["approved"] for s in state["sheets"].values())
    return state, jobs


def test_module_builder_gets_each_members_four_views(tmp_path, monkeypatch):
    state, _ = _jobs(tmp_path, monkeypatch)
    for cid in state["order"]:
        path = tmp_path / f"{cid}.png"
        Image.new("RGB", (128, 128)).save(path)
        state["sheets"][cid] = {"path": str(path), "approved": True}
    for job in plan.part_children(state):
        data = job["input"]
        files = worker._sources_for_cli(data, data["members"])
        instructions = worker._instructions(data, data["members"], {})
        for cid in data["members"]:
            assert files[f"views_{cid}.png"] == tmp_path / f"{cid}.png"
            assert f"views_{cid}.png" in instructions


def test_orbit_images_and_words_stay_with_their_member_on_a_module_retry(tmp_path, monkeypatch):
    state, _ = _jobs(tmp_path, monkeypatch)
    seen = {"cover": {"orbit_12.png": str(tmp_path / "12.png")}, "case": {"orbit_7.png": str(tmp_path / "7.png")}}
    for pictures in seen.values():
        for path in pictures.values():
            Image.new("RGB", (128, 128)).save(path)
    job, = plan.part_children({**state, "rebuild": ["cover", "case"], "buildFrom": "shape",
                               "buildFeedback": {"cover": "orbit_12.png: retain the rim", "case": "orbit_7.png: keep width"},
                               "orbitReview": {"pictures": seen}})
    retry = {**job["input"], "corrections": {"cover": [{"what": "nonmanifold"}]}}
    assert retry["members"]["cover"]["orbitPictures"] == seen["cover"]
    files = worker._sources_for_cli(retry, ["cover"])
    assert files["orbit_12.png"] == tmp_path / "12.png" and "orbit_7.png" not in files
    prompt = worker._instructions(retry, ["cover"], {})
    assert "retain the rim" in prompt and "nonmanifold" in prompt and "keep width" not in prompt
    retry["members"]["cover"]["sheet"] = measured_drawings(tmp_path, "cover", apertured_mesh(tmp_path))
    assert '"cover": {"front/back"' in worker._instructions(retry, ["cover"], {})


@pytest.mark.parametrize("prompt", [
    "Keep the back open. No markings inside.",
    "侧面的转轴不要缩短，展开和收拢后都能看到内侧刻线。",
])
def test_drawn_concept_uses_the_same_geometry_and_keeps_the_brief(tmp_path, monkeypatch, prompt):
    path = tmp_path / "drawn.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(path)
    store = Store(tmp_path / "catalog")
    projects.update_project(store, projects.get_active_project_id(store), settings={"brief": "Test project guidance"})
    monkeypatch.setattr(gates, "task_id", lambda: "current")
    drawn = image_channel.channel(monkeypatch, [path])
    planner = install_cli(monkeypatch, [json.dumps(_plan()), json.dumps({"details": {}, "missing": {}})])
    state = model_3d.prepare(store, {"prompt": prompt, "assetType": "rigid_assembly"})
    with run_context(store, receipts=True):
        state.update(plan.intake(state))
        assert state["inputKind"] == "text" and len(drawn) == 1
        assert state["conceptSource"]["origin"] == "drawn"
        assert prompt in drawn[0][1] and "Test project guidance" in drawn[0][1]
        with Image.open(state["conceptPath"]) as stored, Image.open(path) as drawn_image:
            assert np.array_equal(stored, drawn_image.convert("RGBA"))
        state["surfaceStudy"] = STUDIED
        state.update(plan.split(state))
        assert len(planner.calls) == 2 and all(prompt in call["instruction"] for call in planner.calls)
        assert all("image model drew" in call["instruction"] for call in planner.calls)
        assert model_3d._inactive_graphs(state) == {"build", "materials"}
        assert all(job["input"]["prompt"] == prompt for job in sheets.sheet_children(state))
        _reviewed_drawings(state, tmp_path)
        delta = plan.contract(state)
        delta["components"] = merge(state["components"], delta["components"])
        state.update(delta)
        jobs = plan.part_children(state)
        assert jobs == plan.part_children({**state, "inputKind": "concept", "surfaceStudy": STUDIED})
        assert all(s["verified"] and s["approved"] for s in state["sheets"].values())
        assert len(jobs) == 4 and all(j["graph"] == "module" for j in jobs)
        for job in jobs:
            data = job["input"]
            assert data["conceptSource"] == state["conceptSource"]
            assert "image model drew" in worker._instructions(data, data["members"], {})
            assert prompt in worker._instructions(data, data["members"], {})
            assert worker._sources_for_cli(data, data["members"])["concept.png"] == Path(state["conceptPath"])
        [repair] = plan.part_children({**state, "rebuild": ["cover"], "buildFrom": "shape",
                                      "buildFeedback": {"cover": "correct the cut"}})
        data = repair["input"]
        assert list(data["members"]) == ["cover"]
        instructions = worker._instructions(data, ["cover"], {})
        assert prompt in instructions and "correct the cut" in instructions


def test_too_many_members_take_a_new_plan_and_not_repaired_rows(tmp_path, monkeypatch):
    allow_kinds(monkeypatch, 5)
    concept = tmp_path / "concept.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(concept)
    crowded = _plan()
    crowded["modules"]["housing"]["members"].append(["lamp", "Lamp", "Round lamp", ["glass"], "no_such_finish", [[0, 1, 1, 0.2, 0.2, 0.2, 0]]])
    box = {"centerYUp": [0, 1.1, 0], "sizeYUp": [4, 2.2, 2], "imageBox": [0.1, 0.1, 0.8, 0.8]}
    cli = install_cli(monkeypatch, [json.dumps(crowded), json.dumps(_plan()),
                                    json.dumps({"details": {"case": ["a lamp on the roof"]}, "missing": {}, "boxes": {"case_1": box}})])
    with run_context(FakeStore(tmp_path)):
        update = plan.split({"inputKind": "concept", "surfaceStudy": STUDIED, "assetType": "rigid_assembly", "conceptPath": str(concept)})
    assert "6 part types; at most 5 are allowed" in cli.calls[1]["instruction"] and "Repair the listed" not in cli.calls[1]["instruction"]
    assert '"case_1":{"centerYUp":[0.0,1.0,0.0]' in cli.calls[2]["instruction"]
    (case,) = update["components"]["case"]["placements"]
    assert case["sizeYUp"] == [4, 2.2, 2] and case["imageBox"] == [0.1, 0.1, 0.8, 0.8]


def test_a_member_without_room_goes_into_the_details_of_its_host(tmp_path, monkeypatch):
    allow_kinds(monkeypatch, 5)  # as many as the plan has
    concept = tmp_path / "concept.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(concept)
    lamp = ["lamp", "Lamp", "Round lamp", ["glass"], "skin", [[0, 1, 1, 0.2, 0.2, 0.2, 0]]]
    cli = install_cli(monkeypatch, [json.dumps(_plan()), json.dumps({"details": {}, "missing": {"housing": [lamp]}}),
                                    json.dumps({"details": {"case": ["a round lamp on the front"]}, "missing": {}})])
    with run_context(FakeStore(tmp_path)):
        update = plan.split({"inputKind": "concept", "surfaceStudy": STUDIED, "assetType": "rigid_assembly", "conceptPath": str(concept)})
    lead, look, refused = (call["instruction"] for call in cli.calls)
    assert "at most 5 members" in lead
    assert "room for 0 more members" in look and "there is room for 0" in refused
    assert len(update["order"]) == update["partLimit"] == 5
    assert update["components"]["case"]["details"] == ["frame", "a round lamp on the front"]


@pytest.mark.parametrize("where", ["in the plan", "in the second look"])
def test_a_plan_that_needs_its_own_builders_has_no_more_kinds_than_one_in_modules(tmp_path, monkeypatch, where):
    allow_kinds(monkeypatch, 6)  # one more than the plan has
    monkeypatch.setattr(plan.pictures, "drawer", lambda ctx: "somebody")
    concept = tmp_path / "concept.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(concept)
    dragon = ["dragon", "Dragon", "Coiled dragon", ["scales"], "skin", [[0, 3, 0, 1, 1, 1, 0]], {"formType": "organic", "drawingMethod": "picture"}]
    extra = ["lamp", "Lamp", "Round lamp", ["glass"], "skin", [[0, 1, 1, 0.2, 0.2, 0.2, 0]], HARD]
    whole, crowded, first = _plan(), _plan(), _plan()
    whole["modules"]["housing"]["members"].append(dragon)
    crowded["modules"]["housing"]["members"] += [dragon, extra]
    by_part, too_many = (json.dumps({**module_plan.expand(one)[0], "notes": "",
                                        "includeColliders": False, "category": "large_prop"}) for one in (whole, crowded))
    modules = [json.dumps(whole)] if where == "in the plan" else [
        json.dumps(first), json.dumps({"details": {}, "missing": {"housing": [dragon, extra]}}), json.dumps({"details": {}, "missing": {"housing": [dragon]}})]
    listed = plan.normalise_parts(module_plan.expand(crowded)[0]["parts"])[-1]
    lamp = {"missing": [{key: listed[key] for key in ("id", "label", "description", "details", "formType", "drawingMethod", "placements")}]}
    cli = install_cli(monkeypatch, [*modules, too_many, by_part, json.dumps(lamp), json.dumps({"missing": []})])
    with run_context(FakeStore(tmp_path)) as ctx:
        update = plan.split({"inputKind": "concept", "surfaceStudy": STUDIED, "assetType": "rigid_assembly", "conceptPath": str(concept)})
    asked = [call["instruction"] for call in cli.calls]
    if len(modules) > 1:
        assert "room for 1 more members" in asked[1] and "there is room for 1" in asked[2]
    split, refused, look, no_room = asked[len(modules):]
    assert "at most 6 part types" in split and "7 part types; at most 6 are allowed" in refused
    assert "There is no room for more part types" in look and "there is room for 0" in no_room
    assert update["modulePlan"] is None and len(update["order"]) == update["partLimit"] == 6 and not ctx.doubts


def test_organic_members_that_stay_in_modules_count_like_any_other(tmp_path, monkeypatch):
    allow_kinds(monkeypatch, 5)
    monkeypatch.setattr(plan.pictures, "drawer", lambda ctx: None)
    concept = tmp_path / "concept.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(concept)
    fits, crowded = _plan(), _plan()
    fits["modules"]["housing"]["members"][1][6] = {"formType": "organic", "drawingMethod": "picture"}
    crowded["modules"]["housing"]["members"].append(["dragon", "Dragon", "Coiled dragon", ["scales"], "skin", [[0, 3, 0, 1, 1, 1, 0]], {"formType": "organic", "drawingMethod": "picture"}])
    cli = install_cli(monkeypatch, [json.dumps(crowded), json.dumps(fits), json.dumps({"details": {}, "missing": {}})])
    with run_context(FakeStore(tmp_path)) as ctx:
        update = plan.split({"inputKind": "concept", "surfaceStudy": STUDIED, "assetType": "rigid_assembly", "conceptPath": str(concept)})
    assert "6 part types; at most 5 are allowed" in cli.calls[1]["instruction"]
    assert update["modulePlan"] and len(update["order"]) == update["partLimit"] == 5
    assert [doubt["componentId"] for doubt in ctx.doubts] == ["cover"]


def test_mirrored_detail_repair_preserves_exterior_and_master(tmp_path):
    box = ["box", "coat", -20, 0, 0, 40, 55, 60, {"axis": "z", "cut": 12, "bevel": 5, "mirror": "x", "detail": 1}]
    recipe = {
        "solids": [box],
        "constructionVersion": 3,
        "size": [1.0, 0.5, 2.0],
        "purpose": "highpoly",
        "density": 1024,
        "tileSize": 512,
        "palette": validate_palette({"coat": ["667788", 0.3, 0.25]}),
    }
    fixed, edits = worker._parting_lines(recipe)
    assert edits == [0]
    changed = fixed["solids"][0]
    assert changed[2] - changed[5] / 2 == pytest.approx(-40) and changed[2] + changed[5] / 2 < 0
    assert recipe["solids"][0][2:6] == [-20, 0, 0, 40]
    assert not worker._parting_lines({**recipe, "geometrySha256": "sealed"})
    for overrides in ({"rotate": [0, 10, 0]}, {"detail": 0}, {"array": [2, 0, 30, 0]}, {"mirror": "xy"}):
        preserve = box[:-1] + [{**box[-1], **overrides}]
        assert not worker._parting_lines({**recipe, "solids": [preserve]})
    row = {"component": {"placements": [{"sizeYUp": recipe["size"]}]}}
    state = {"members": {"a": row}, "platform": "pc", "round": 1}
    with run_context(FakeStore(tmp_path)):
        state.update(worker._compile_stage(state, "shape", {"a": recipe}))
        state.update(worker._compile_stage(state, "maps"))
        draft = state["drafts"]["a"]
        original = Path(draft["constructionPath"]).read_bytes()
        report = worker._check_member("a", draft, row, "pc")
        assert not report["ok"]
        new = worker._repair_parting_lines(state, "a", draft, report)
        assert new and new["checks"]["ok"] and new["triangles"] == draft["triangles"]
        assert new["partingLineRepair"]["indices"] == [0]
        assert new["constructionPath"] != draft["constructionPath"]
        assert Path(draft["constructionPath"]).read_bytes() == original


def test_locked_finish_keeps_contact_faults_without_asking_for_an_impossible_mesh_edit(tmp_path, monkeypatch):
    recipe = {
        "solids": [["box", "coat", 0, 0, 0, 100, 100, 100]],
        "constructionVersion": 19, "size": [0.02, 0.03, 0.01], "purpose": "highpoly",
        "density": 1024, "tileSize": 512,
        "palette": validate_palette({"coat": ["667788", 0.3, 0.25]}),
    }
    component = {"id": "a", "details": ["face"], "placements": [{"sizeYUp": recipe["size"]}]}
    base = {"component": component}
    conflict = {"kind": "mount_gap", "member": "a", "peer": "b", "gapM": 0.008, "toleranceM": 0.005}

    def compile_one(item):
        context = {"members": {"a": base}, "round": 1}
        made = worker._compile_stage(context, "maps", {"a": item})["drafts"]["a"]
        checks = worker._check_member("a", made, base, "pc")
        return {**made, "checks": checks}

    with run_context(FakeStore(tmp_path)):
        prior = {**compile_one(recipe), "viewReview": {"passed": False, "faults": [{"fix": "mat"}]}}
        row = {**base, "start": "mat", "previous": prior}
        edited = {**recipe, "palette": validate_palette({"coat": ["908070", 0.3, 0.4]})}
        part = compile_one(edited)
        assert prior["checks"]["ok"] and part["checks"]["ok"]
        part["checks"] = worker.with_contacts(part["checks"], [conflict], ["b"])
        state = {"members": {"a": row}, "drafts": {"a": part}, "round": 1, "previews": {}}
        result = assembly_review.queue(state)
        assert not result["corrections"] and worker.pending_finish("a", row, prior, part)
        assert result["drafts"]["a"]["checks"] == part["checks"] and not part["checks"]["ok"]
        assert not worker.pending_finish("a", row, {**prior, "accepted": True}, part)
        assert not worker.pending_finish("a", row, {**prior, "sha256": "other"}, part)
        assert assembly_review.queue({**state, "members": {"a": {**row, "start": "shape"}}})["corrections"]
        for changes in ({"issues": ["other"]}, {"failedMetrics": [["topology", "a"]]}, {"source": {}},
                        {"faults": []}, {"dryRunContacts": {}}):
            failed = {**part, "checks": {**part["checks"], **changes}}
            assert not worker.pending_finish("a", row, prior, failed)
            assert assembly_review.queue({**state, "drafts": {"a": failed}})["corrections"]
        changed = compile_one({**edited, "solids": [["box", "coat", 0, 0, 0, 100, 100, 100, {"bevel": 3}]]})
        changed["checks"] = worker.with_contacts(changed["checks"], [conflict], ["b"])
        assert worker.locked_contact_faults(row, changed)
        assert not worker.pending_finish("a", row, prior, changed)
        # A source pointer cannot excuse even a small geometry change. A real repaint
        # can verify the actual buffers without compiling either design again.
        same = {**part, "geometrySourceSha256": prior["sha256"]}
        with monkeypatch.context() as protected:
            protected.setattr(worker.module_lods, "detail_shells", lambda *a: pytest.fail("geometry regenerated"))
            assert worker.pending_finish("a", row, prior, same)
            assert not worker.pending_finish("a", row, prior, dict(changed, geometrySourceSha256=prior["sha256"]))
            contact = {**same, "viewReview": prior["viewReview"]}
            assert worker._finish_only({**row, "previous": contact}, contact)
            broken = {**contact, "checks": {**contact["checks"], "failedMetrics": [["uv", "bad"]]}}
            assert not worker._finish_only({**row, "previous": broken}, broken)
        Path(part["glbPath"]).write_bytes(b"changed")
        with pytest.raises(worker.Problem):
            worker.pending_finish("a", row, prior, part)


def test_a_gap_outside_the_placement_boxes_cannot_be_fixed_by_resculpting(monkeypatch):
    monkeypatch.setattr(assemble, "_max_rework", lambda: 2)
    placement = {"centerYUp": [0., 0., 0.], "sizeYUp": [.4, .5, .6]}
    a = {"mountOn": ["b"], "placements": [placement]}
    b = {"placements": [{**placement, "centerYUp": [.6, 0., 0.], "rotationYDeg": 90.}]}
    part = {"sha256": "model", "constructionSha256": "source", "attempts": 1}
    conflict = {"kind": "mount_gap", "member": "a", "peer": "b", "gapM": .12, "toleranceM": .005}
    checks = {"source": worker._check_source(part), "failedMetrics": []}
    part["checks"] = worker.with_contacts(checks, [conflict], ["b"])
    state = {"members": {"a": {"component": a}}, "layout": {"b": {"component": b}},
             "round": 1, "drafts": {"a": part}, "previews": {}}
    scheduled = assembly_review.queue(state)
    assert not scheduled["corrections"] and not scheduled["best"]["a"]["checks"]["ok"]
    whole = {"order": ["a"], "components": {"a": a, "b": b}, "built": {"a": part}}
    verdict = {"memberReviews": {"a": {"accept": True}}, "issues": [], "missing": [], "accept": True}
    result = assembly_review.apply(whole, verdict)
    assert not verdict["accept"] and not result["a"]["review"]["accept"]
    assert verdict["issues"][0]["from"] == "placement" and not assemble._to_rebuild(verdict)
    summary = assembly_review.breakdown({"verdict": verdict})
    assert summary["meshFailures"] == 0 and summary["problems"]["placement"] == 1
    # A separate technical fault, missing link or another copy within reach
    # cannot be attributed solely to a placement.
    other = {**part["checks"], "failedMetrics": [["topology", "degenerate_faces"]]}
    assert not worker.misplaced(whole, "a", {**part, "checks": other})
    assert not worker.misplaced({**whole, "components": {"a": {"placements": [placement]}, "b": b}}, "a", part)
    b["placements"].append({**placement, "centerYUp": [.401, 0., 0.]})
    assert assembly_review.queue(state)["corrections"]["a"] == part["checks"]["issues"]


def test_an_earlier_gap_needs_the_assembled_measurement_and_a_fresh_fit_on_the_current_parts(tmp_path):
    recipe = {
        "solids": [["box", "coat", 0, 0, 0, 100, 100, 100]],
        "constructionVersion": 19, "size": [0.2, 0.3, 0.1], "purpose": "highpoly",
        "density": 1024, "tileSize": 512,
        "palette": validate_palette({"coat": ["667788", 0.3, 0.25]}),
    }
    place = {"id": "left", "centerYUp": [0, 0, 0], "sizeYUp": recipe["size"]}
    other = {**place, "id": "right", "centerYUp": [0.2, 0, 0]}
    component = {"id": "a", "placements": [place], "mountOn": ["b"]}
    row = {"component": component}
    with run_context(FakeStore(tmp_path)) as ctx:
        made = worker._compile_stage({"members": {"a": row}, "round": 1}, "maps", {"a": recipe})["drafts"]["a"]
        report = worker._check_member("a", made, row, "pc")
        assert report["ok"]
        fault = {"kind": "mount_gap", "member": "a", "peer": "b", "gapM": 0.008, "toleranceM": 0.005}
        old = worker.with_contacts(report, [fault], ["b"])
        part = {**made, "checks": old, "viewReview": {"passed": True}}
        measured = {"pair": ["b", "a"], "nodes": ["right", "left"], "ok": True, "contactRequired": True,
                    "gapM": 0.0, "clearanceState": "touching"}
        interfaces = {"clearanceStatus": "ready", "ok": True, "sendBacks": [], "interfaceChecks": [measured]}
        state = {"order": ["a", "b"], "assembly": {"procedural": True}, "interfaces": interfaces,
                 "components": {"a": component, "b": {"id": "b", "placements": [other]}},
                 "assetType": "rigid_assembly", "platform": "pc", "built": {"a": part, "b": {**made, "checks": report}}}
        update = worker.renew_checks(state, ctx)
        assert update["a"]["checks"]["ok"] and update["a"]["review"]["pending"]
        assert update["a"]["checkHistory"][0]["checks"] == old and not part["checks"]["ok"]
        for change in ({"clearanceStatus": "partial"}, {"interfaceChecks": []}, {"ok": False},
                       {"interfaceChecks": [{**measured, "nodes": ["left", "other"]}]},
                       {"interfaceChecks": [{**measured, "gapM": 0.008}]}):
            assert not worker.renew_checks({**state, "interfaces": {**interfaces, **change}}, ctx)
        other["centerYUp"] = [0.21, 0, 0]
        assert not worker.renew_checks(state, ctx)
        Path(made["glbPath"]).write_bytes(b"changed")
        with pytest.raises(worker.Problem):
            worker.renew_checks(state, ctx)


def test_only_finish_changes_bound_to_the_returned_draft_reach_the_parent(tmp_path):
    palette = validate_palette({"a": ["8899aa", 0.3, 0.6], "b": ["bb9977", 0.3, 0.2]})
    spec = {"design": {"palette": palette}, "members": {"first": {}, "next": {}, "same": {}}}
    jobs = [{"graph": "module", "key": "unit", "input": spec}]
    first = validate_palette({**palette, "a": ["8899aa", 0.5, 0.6]})
    revised = validate_palette({"a": ["8899aa", 0.8, 0.6], "b": ["bb9977", 0.6, 0.2]})
    recipes = {}
    for cid, finish, values in [("first", "a", first), ("next", "b", revised), ("same", "a", palette)]:
        recipes[cid] = {"purpose": "highpoly", "constructionVersion": 19, "palette": values,
                        "size": [0.2, 0.2, 0.2], "density": 1024, "tileSize": 512,
                        "solids": [["box", finish, 0, 0, 0, 100, 100, 100]]}
    with run_context(FakeStore(tmp_path)):
        parts = worker._compile_stage({**spec, "round": 1}, "maps", recipes)["drafts"]
        result = {"key": "unit", "status": "completed", "output": {"parts": parts, "palettePatch": revised}}
        a, b, original = module_plan.member_results(jobs, [result])
        assert a["palettePatch"] == {"a": first["a"]}
        assert b["palettePatch"] == {"b": revised["b"]}
        assert "palettePatch" not in original
        Path(parts["first"]["glbPath"]).write_bytes(b"changed")
        with pytest.raises(worker.Problem):
            list(module_plan.member_results(jobs, [result]))


def test_renew_only_legacy_failed_measurements_on_matching_files(tmp_path):
    recipe = {
        "solids": [["box", "coat", 0, 0, 0, 100, 100, 100]],
        "constructionVersion": 14, "size": [0.02, 0.03, 0.01], "purpose": "highpoly",
        "density": 1024, "tileSize": 512,
        "palette": validate_palette({"coat": ["667788", 0.3, 0.25]}),
    }
    component = {"id": "a", "details": ["face"], "placements": [{"sizeYUp": recipe["size"]}]}
    members = {"a": {"component": component}}
    with run_context(FakeStore(tmp_path)) as ctx:
        part = worker._compile_stage({"members": members, "round": 1}, "maps", {"a": recipe})["drafts"]["a"]
        report = worker._check_member("a", part, members["a"], "pc")
        assert report["ok"] and report["metrics"]["uv"]["packingEfficiencyPct"] < 1
        old = {k: v for k, v in report.items() if k != "source"}
        old.update(ok=False, score=7, issues=["historical finding"],
                   faults=[{"id": "module", "fix": "shape", "text": "arbitrary wording", "severity": "error"}])
        review = {"sha256": part["sha256"], "mode": assembly_review.MODE, "accept": True}
        approved = {**part, "checks": {**old, "ok": True}, "review": review}
        failed = {**part, "checks": old, "review": review, "viewReview": {"passed": True}, "accepted": True}
        state = {"order": ["a", "b"], "components": {"a": component, "b": {**component, "id": "b"}},
                 "assetType": "rigid_assembly", "platform": "pc", "built": {"a": failed, "b": approved}}
        frozen = deepcopy(state)
        update = worker.renew_checks(state, ctx)
        assert state == frozen
        assert list(update) == ["a"]
        fresh = update["a"]
        assert fresh["checks"] == report and fresh["review"]["pending"] and not fresh["accepted"]
        assert fresh["viewReview"] == failed["viewReview"] and fresh["sha256"] == part["sha256"]
        assert fresh["checkHistory"] == [{"checks": old, "review": review, "accepted": True}]
        updated = {**state, "built": {**state["built"], **update}}
        assert not worker.renew_checks(updated, ctx)
        assert list(assembly_review.requested(updated, {})[0]) == ["a"]
        with pytest.raises(ValueError, match="visual evidence"):
            assembly_review.apply(updated, {"issues": [], "missing": []})
        # Re-measuring UV must not remove failed contact checks or promote unrelated findings.
        collision = worker.with_contacts(old, [{"kind": "penetration", "peer": "b", "penetrationPct": 7}], ["b"])
        reports = {**state, "built": {"a": {**failed, "checks": collision}}}
        again = worker.renew_checks(reports, ctx)
        assert not again["a"]["checks"]["ok"]
        assert again["a"]["checks"]["dryRunContacts"] == collision["dryRunContacts"]
        assert [x["id"] for x in again["a"]["checks"]["faults"]] == ["dry_run_contacts"]
        assert not worker.renew_checks({**state, "built": again}, ctx)
        for changed in ({"faults": [{"id": "unknown"}]}, {"source": {"version": 100}}):
            assert not worker.renew_checks({**state, "built": {"a": {**failed, "checks": {**old, **changed}}}}, ctx)
        for field in ("glbPath", "constructionPath"):
            source = Path(part[field])
            original = source.read_bytes()
            source.write_bytes(original + b" ")
            with pytest.raises(worker.Problem):
                worker.renew_checks(state, ctx)
            source.write_bytes(original)


def test_local_frame_uses_actual_visible_copy_and_aspect():
    a = {"id": "first", "centerYUp": [0, 0, 0], "sizeYUp": [2, 1, 1]}
    b = {**a, "id": "visible", "mirrorX": True, "imageBox": [0.2, 0.2, 0.8, 0.8]}
    part = {"placements": [a, b], "joint": {"origin": [1, 0, 0]}}
    camera = {
        "azimuthDeg": 0,
        "elevationDeg": 0,
        "distance": 8,
        "target": [0, 0, 0],
        "image": {"scale": 0.2, "aspect": [1600, 800], "offset": [0.5, 0.5]},
    }
    result = worker._local_frame(part, camera)
    assert result["pivotLocal"] == [50, 0, 0]
    np.testing.assert_allclose(result["imageAxes"], [[-400, 0], [0, -400], [0, 0]])
    b["rotationXDeg"] = 30
    assert worker._local_frame(part, camera)["imageAxes"][2][1] > 0
    assert "imageAxes" not in worker._local_frame(part, {**camera, "ambiguous": True})
    other = {**camera, "elevationDeg": 5}
    pair = {**camera, "ambiguous": True, "candidates": [camera, other]}
    evidence = worker._local_frame(part, pair)
    assert evidence["pivotLocal"] == [50, 0, 0]
    assert evidence["imageAxes"][0][0] < 0 and evidence["imageAxes"][2][1] > 0
    assert max(evidence["imageAxesError"]) > 0
    assert evidence == worker._local_frame(part, {**pair, "candidates": [other, camera]})
    for bad in ({"azimuthDeg": 180}, {"elevationDeg": 60}, {"distance": None}, {"elevationDeg": -30}):
        pair["candidates"] = [camera, other, {**camera, **bad}]
        assert worker._local_frame(part, pair) == {"pivotLocal": [50, 0, 0]}


def test_inventory_scan_requires_regional_evidence_and_outer_edges(monkeypatch):
    fg = np.zeros((100, 100), bool)
    fg[10:90, 10:90] = True
    monkeypatch.setattr(blockout, "concept_mask", lambda image, *, measurement: (fg, None))

    def ready(boxes):
        rows = [{"details": ["a", "b", "c"], "placements": [{"imageBox": b}]} for b in boxes]
        return module_plan.inventory_complete(module_plan.inventory_coverage(rows, None))

    assert not ready([[0, 0, 1, 1]])
    assert ready([[0.1, 0.1, 0.9, 0.9]])
    assert module_plan.inventory_complete(module_plan.inventory_coverage([
        {"details": [], "placements": [{"imageBox": [0.1, 0.1, 0.9, 0.9]}]}
    ], None))
    tiles = [[x, y, x + 0.4, y + 0.4] for x in (0.1, 0.5) for y in (0.1, 0.5)]
    assert ready(tiles)
    assert not ready(tiles[:-1])
    tiles[0][0] = 0.12
    assert not ready(tiles)
    assert not ready([*tiles, None])


def test_module_scope_and_rework(tmp_path, monkeypatch):
    state, jobs = _jobs(tmp_path, monkeypatch)
    assert len(jobs[0]["input"]["members"]) == 2
    edited = plan.part_children({**state, "rebuild": ["cover"], "buildFrom": "shape", "buildFeedback": {"cover": "thin edge"}})
    assert len(edited) == 1
    (job,) = edited
    assert job["key"] == "housing"
    assert list(job["input"]["members"]) == ["cover"]
    assert set(job["input"]["layout"]) == set(state["order"])
    assert job["input"]["members"]["cover"]["request"] == "thin edge"
    results = list(module_plan.member_results(jobs, [{"key": "housing", "status": "failed", "error": "oops"}]))
    assert [r["key"] for r in results] == ["case", "cover"]
    assert all(r["status"] == "failed" for r in results)


@pytest.mark.parametrize("fault, asked", [(OSError("the disk is full"), 1), (ValueError("folded over"), 2)])
def test_the_answer_for_all_modules_serves_the_next_try_unless_it_cannot_be_built(tmp_path, monkeypatch, fault, asked):
    answers, faults = [], [fault]
    palette = {"steel": ["47582a", 0.5, 0.4, {}, 0, 1, 1]}

    def ask(*_, **__):
        answers.append(1)
        return answered({"wall": {"size": [1, 1, 1], "palette": palette, "solids": [["box", "steel", 0, 0, 0, 100, 100, 100]],
                                  "number": len(answers)}})

    def compile_stage(state, stage, recipes):
        if faults:
            raise faults.pop()
        return {"drafts": recipes}

    for name, stand_in in (("_active", lambda state: ["wall"]), ("_sources", lambda *_: {}), ("_sources_for_cli", lambda *_: {}),
                           ("_instructions", lambda *_, **kw: "build"), ("_compile_stage", compile_stage)):
        monkeypatch.setattr(worker, name, stand_in)
    monkeypatch.setattr(worker.ai, "ask", ask)
    state = {"design": {"palette": palette}, "members": {"wall": {}}}
    with run_context(FakeStore(tmp_path)):
        with pytest.raises(type(fault)):
            worker.module_shape(state)
        update = worker.module_shape(state)
        assert update["drafts"]["wall"]["number"] == len(answers) == asked
        worker.module_shape({**state, "round": update["round"]})
    assert len(answers) == asked + 1, "another round is another question"


def test_a_broken_member_is_repaired_on_its_own_and_moving_parts_keep_their_pivot(tmp_path, monkeypatch):
    _, jobs = _jobs(tmp_path, monkeypatch)
    state = jobs[0]["input"]
    case = ["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 3, "rim": "edge"}]
    cover = ["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 5}]
    overlapping = ["box", "skin", -20, 0, 0, 40, 55, 60, {"cut": 12, "bevel": 5, "mirror": "x"}]
    agent = install_cli(monkeypatch, [
        json.dumps({"members": {"case": [case], "cover": [overlapping]}}),
        json.dumps({"patches": {"cover": {"replace": {"0": cover}}}}),
    ])
    first = None
    with run_context(Store(tmp_path / "catalog"), program="codex") as ctx:
        for _ in range(2):
            for step in (worker.module_shape, worker.module_maps, worker.module_check, worker.module_review):
                ctx.node_id = step.__name__
                state.update(step(state))
            if first is None:
                first = state["drafts"]["case"]
                assert first["checks"]["ok"], first["checks"]["issues"]
                assert list(state["corrections"]) == ["cover"] and worker.route_module_review(state) == "module_shape"
    assert [call["cli"] for call in agent.calls] == ["codex", "codex"]
    assert worker.route_module_review(state) == "__end__"
    parts = worker.module_output(state)["parts"]
    assert parts["case"] == first
    assert parts["cover"]["attempts"] == 2 and parts["cover"]["checks"]["ok"]
    path = Path(state["previews"]["glbPath"])
    assert _measure_glb_mesh_stats(path)["quadRatio"] == 1
    doc = _load_glb(path)
    nodes = {n["name"]: n for n in doc.gltf["nodes"]}
    assert len(nodes) == 2
    np.testing.assert_allclose(nodes["cover_1"]["translation"], [0, 2, -0.95])
    for mesh in doc.gltf["meshes"]:
        for prim in mesh["primitives"]:
            tangents = _read_accessor(doc, prim["attributes"]["TANGENT"], "VEC4")
            np.testing.assert_allclose(np.linalg.norm(tangents[:, :3], axis=1), 1, atol=1e-6)


SOLIDS = [
    ["box", "a", 0, 0, 0, 40, 10, 40],
    ["box", "a", 0, 0, 0, 100, 20, 100, {"cut": 5, "bevel": 1}],
    ["box", "b", 0, 3, 0, 10, 10, 10, {"scatter": {"on": 1, "count": 5}}],
    ["box", "a", 9, 0, 0, 10, 10, 10],
]


@pytest.mark.parametrize("patch", [
    pytest.param({"add": {}}, id="unknown-kind-of-change"),
    pytest.param({"replace": {}}, id="no-change"),
    pytest.param({"remove": [-1]}, id="remove-outside-the-list"),
    pytest.param({"remove": [1]}, id="remove-the-surface-another-one-is-scattered-on"),
    pytest.param({"remove": [0], "replace": {"0": SOLIDS[1]}}, id="remove-and-replace-the-same"),
    pytest.param({"remove": [0], "edit": {"0,3": {"w": 2}}}, id="remove-and-edit-the-same"),
    pytest.param({"edit": {"1": {"cx": 5}}, "replace": {"1": SOLIDS[0]}}, id="edit-and-replace-the-same"),
    pytest.param({"edit": {"0,1": {"w": 2}, "1": {"h": 3}}}, id="edit-the-same-twice"),
    pytest.param({"edit": {"0,,2": {"w": 2}}}, id="empty-index"),
    pytest.param({"edit": {"3,4": {"w": 2}}}, id="edit-outside-the-list"),
    pytest.param({"edit": {"-1": {"cy": 1}}}, id="negative-index"),
    pytest.param({"edit": {"0": {"kind": "ring"}}}, id="edit-of-the-kind"),
])
def test_a_repair_that_does_not_fit_is_refused(patch):
    with pytest.raises(ValueError):
        worker._changes(SOLIDS, patch)


def test_a_repair_changes_only_what_it_names():
    saved = json.dumps(SOLIDS)
    edited = worker._changes(SOLIDS, {"edit": {"1": {"cy": 4, "bevel": None, "taper": [90, 75], "finish": "b"}}})
    assert edited == [SOLIDS[0], ["box", "b", 0, 4, 0, 100, 20, 100, {"cut": 5, "taper": [90, 75]}], *SOLIDS[2:]]
    several = worker._changes(SOLIDS, {"edit": {"0, 1,3": {"finish": "edge"}}})
    assert [row[1] for row in several] == ["edge", "edge", "b", "edge"]
    # What is scattered on another surface follows it to its new place.
    assert worker._changes(SOLIDS, {"remove": [0]})[1][-1]["scatter"]["on"] == 0
    assert json.dumps(SOLIDS) == saved


def test_a_revision_asks_for_patches_and_only_new_members_are_created():
    members = {p["id"]: {"component": p} for p in plan.check_split(module_plan.expand(_plan())[0], 6)["parts"]}
    state = {"members": members, "moduleId": "housing", "design": _plan(), "layout": {}, "camera": {}}
    old = [["box", "skin", i, 0, 0, 1, 1, 1] for i in range(4)]
    create = 'Output {"members"'
    revision = worker._instructions(state, ["case"], {"case": old})
    assert create not in revision and '"previous":{"case":{"0":' in revision
    assert create in worker._instructions(state, ["case"], {})
    assert create in worker._instructions(state, ["case", "cover"], {"case": old})


def test_one_representative_unit_preserves_other_world_instances_and_joint_pivots(tmp_path):
    def placement(name, x, size, area):
        return {"id": name, "centerYUp": [x, 1, 0], "sizeYUp": [size, 1, 1], "imageBox": [0, 0, area, area]}

    components = {
        "base": {"id": "base", "placements": [placement("b0", 0, 4, 0.1), placement("b1", 12, 4, 0.5)]},
        "arm": {
            "id": "arm",
            "joint": {"parent": "base", "origin": [-1, 0, 0]},
            "placements": [placement("a0", 0, 3, 0.2), placement("a1", 12, 3, 0.4)],
        },
        "pin": {
            "id": "pin",
            "placements": [placement(f"p{i}", x, 0.5, 0.05) for i, x in enumerate([13, -1, 11, 1])],
        },
    }
    built = {cid: {"glbPath": __file__} for cid in components}
    items, _, missing = assemble.assembly_items({"built": built, "components": components})
    assert not missing
    original = deepcopy((components, items))
    unit = worker._prototype_items(components, items)
    assert [entry["id"] for entry in unit] == ["b1", "a1", "p0", "p2"]
    assert unit[1]["pivotYUp"] == [11, 0, 0]
    assert (components, items) == original
    assert len(items) == 8


def test_adaptive_resolution_keeps_every_solid_and_finish():
    recipe = {
        "solids": [
            ["box", "body", 0, 0, 0, 100, 80, 90, {"bevel": 2, "rim": "edge"}],
            ["cylinder", "metal", 0, 40, 0, 55, 20, 55, {"n": 32}],
        ],
        "size": [1, 1, 1],
        "target": 400,
    }
    before = module_lods.detail_shells(recipe)
    recipe["target"] = module_lods._count(before) - 4
    fitted = module_lods.fit_budget(recipe)
    after = module_lods.detail_shells(json.loads(json.dumps(fitted)))
    assert module_lods._count(after) <= recipe["target"]
    assert [(s.source, set(s.finishes)) for s in after] == [(s.source, set(s.finishes)) for s in before]


def test_one_shared_review_preserves_independent_evidence_and_repair_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(ai, "media_types", lambda ctx, **_: frozenset())  # who looks at it turning round: tests/backend/workflow/test_media_review.py
    root, jobs = _jobs(tmp_path, monkeypatch)
    state = jobs[0]["input"]
    assert state["design"]["reviewMode"] == assembly_review.MODE
    members = {cid: [["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 3}]] for cid in state["members"]}
    result = {
        "parts": {
            "case": {"visualPass": True, "seen": 1, "score": 9.1, "features": "YY"},
            "cover": {"visualPass": False, "seen": 1, "score": 6.4, "features": "NY"},
        },
        "visualPass": False, "missing": [], "score": 7.4,
        "issues": [{"componentId": "cover", "from": "shape", "what": "needs relief", "kind": "opening"}],
        "grades": dict.fromkeys(assembly_review.AXES, 7.3),
    }
    agent = install_cli(monkeypatch, [json.dumps({"members": members}), json.dumps(result)])
    monkeypatch.setattr(programs, "another", lambda store: "claude")
    with run_context(Store(tmp_path / "catalog")) as ctx:
        for step in (worker.module_shape, worker.module_maps, worker.module_check, worker.module_review):
            ctx.node_id = step.__name__
            state.update(step(state))
        assert len(agent.calls) == 1
        assert worker.route_module_review(state) == "__end__", state["corrections"]
        parts = worker.module_output(state)["parts"]
        assert all(row["review"].get("pending") and not row["review"].get("accept") for row in parts.values())
        root.update(order=list(parts), built=parts, assembly={"missing": []}, interfaces={"ok": True})
        ctx.node_id = "highpoly"
        update = assemble.highpoly(root)
        assert len(agent.calls) == 2
        root.update(update)
        a, b = parts["case"], root["built"]["case"]
        assert a["sha256"] == b["review"]["sha256"] and b["review"]["accept"]
        assert root["built"]["cover"]["review"]["checklist"][0]["present"] == "no"
        assert root["verdict"]["issues"][0]["kind"] == "opening"
        assert not root["verdict"]["accept"]
        decision = assemble.judge_highpoly(root)
        assert decision["selectedParts"] == ["cover"]
        revision = assemble.apply_highpoly(root, decision)
        assert revision["rebuild"] == ["cover"] and revision["reviewRound"] == 1
        assert list(assembly_review.requested(root, {})[0]) == ["cover"]
        root["built"]["case"]["sha256"] = "mismatch"
        assert set(assembly_review.requested(root, {})[0]) == {"case", "cover"}
        root["built"]["cover"]["attempts"] = 3
        root["reworks"] = {"cover": 2}
        assert assemble.judge_highpoly(root)["action"] == "approve"


@pytest.mark.parametrize("change", ["optional", "minor", "major", "opening", "placement", "brief", "feature", "score",
                                    "old", "incomplete", "missing_angles", "missing_digest", "duplicate", "unrecorded",
                                    "checks", "interface", "missing", "untyped", "patch", "mixed"])
def test_only_minor_issues_with_current_evidence_leave_rework(change):
    from core_daemon.workflow.model3d import part_views

    issue = {"componentId": "id", "from": "shape", "what": "additional edge detail", "kind": "other",
             "priority": "minor", "optional": True}
    raw = {"visualPass": True, "missing": [], "parts": {"id": {"visualPass": True, "seen": 1, "score": 8, "features": "Y"}},
           "score": 8, "grades": dict.fromkeys(assembly_review.AXES, 8), "issues": [issue]}
    proof = {"sheetSha256": "sheet", "modelSha256": "mesh", "comparisonSha256": "image"}
    record = {**proof, "angles": list(part_views.VIEWS), "id": "id"}
    state = {"order": ["id"], "built": {"id": {"sha256": "mesh", "checks": {"ok": True},
                                               "viewReview": {**proof, "passed": True}}},
             "assembly": {"partViews": [record]}, "sheets": {"id": {"sha256": "sheet"}}, "interfaces": {"ok": True}}
    if change == "minor":
        issue.pop("optional")
    elif change == "major":
        issue["priority"] = "major"
    elif change == "opening":
        issue["kind"] = "opening"
    elif change == "placement":
        issue["from"] = "placement"
    elif change == "feature":
        raw["parts"]["id"]["features"] = "N"
    elif change == "score":
        raw["score"] = 5.9
    elif change == "old":
        record["modelSha256"] = "previous"
    elif change == "incomplete":
        record["angles"].pop()
    elif change == "missing_angles":
        record.pop("angles")
    elif change == "missing_digest":
        record.pop("sheetSha256")
    elif change == "duplicate":
        state["assembly"]["partViews"].append({**record, "modelSha256": "other"})
    elif change == "unrecorded":
        state["assembly"]["partViews"] = None
    elif change == "checks":
        state["built"]["id"]["checks"] = {"ok": False}
    elif change == "interface":
        state["interfaces"]["ok"] = False
    elif change == "missing":
        raw["missing"] = ["id"]
    elif change == "untyped":
        issue.pop("kind")
    elif change == "patch":
        raw["shapePatches"] = {"id": {}}
    elif change == "mixed":
        raw["issues"].append({**issue, "priority": "major", "optional": False})
    scored = assemble.make_check(["id"])(raw)
    scored["assessment"] = {"brief": {"status": "unclear" if change == "brief" else "met"}}
    lists = {"id": [{"id": "d1", "kind": "shape", "text": "connector"}]}
    if change in ("feature", "patch"):
        with pytest.raises(ValueError, match="concrete issue|shape patch"):
            assembly_review.validate(raw, scored, lists, state=state)
        return
    v = assembly_review.validate(raw, scored, lists, state=state)
    reviewed = assembly_review.apply(state, v)
    small = ("optional", "minor", "placement", "score")
    assert v["accept"] == (change in small)
    # An unmet assembly brief or interface failure cannot invalidate an unrelated, unchanged part.
    assert reviewed["id"]["review"]["accept"] == (change in (*small, "brief", "interface"))
    assert bool(assemble._to_rebuild(v)) == (change in ("major", "opening", "untyped", "missing", "mixed", "checks"))
    summary = assembly_review.breakdown({**state, "verdict": v})
    assert bool(summary.get("suggestions")) == (change not in ("major", "opening", "untyped"))
    if change in ("old", "incomplete", "missing_angles", "missing_digest", "duplicate", "unrecorded"):
        assert summary["unverifiedParts"] == ["id"] and not v["issues"]
    # A defect that stays is told at the end, an idea beyond the requirements is not one.
    assert [bool(row.get("remains")) for row in v.get("suggestions") or []] == (
        [] if change in ("major", "opening", "untyped") else [change in ("minor", "placement")])
    if change == "placement":
        assert not reviewed["id"]["review"]["corrections"]
        assert not assembly_review.requested({**state, "built": reviewed}, {})[0]
    if change == "mixed":
        assert len(v["issues"]) == 1 and v["issues"][0]["priority"] == "major"


@pytest.mark.parametrize("ids", [("one", "two"), ("二", "一")])
def test_only_the_confirmed_surface_defect_is_returned_for_rework(ids, monkeypatch):
    from core_daemon.workflow.model3d import part_views

    required, optional = ids
    ideas = [{"componentId": optional, "what": "an additional bevel", "from": "shape", "kind": "other",
              "priority": "minor", "optional": True}]
    issue = {"componentId": required, "what": "locked finish was replaced", "from": "mat", "priority": "major"}
    raw = {"visualPass": False, "score": 9.6, "grades": dict.fromkeys(assembly_review.AXES, 9.8),
           "parts": {cid: {"visualPass": cid == optional, "seen": 1, "score": 4, "features": "Y"} for cid in ids},
           "missing": [], "issues": [*ideas, issue]}
    lists = {cid: [{"id": "m1", "kind": "mat", "text": "specified surface"}] for cid in ids}
    proof = {"sheetSha256": "drawn", "modelSha256": "one", "comparisonSha256": "pixels"}
    parts = {cid: {"sha256": "one", "checks": {"ok": True},
                   "viewReview": {**proof, "passed": True}, "attempts": 1} for cid in ids}
    state = {"prompt": "Keep the finish I requested.", "order": list(reversed(ids)), "built": parts,
             "components": {cid: {"id": cid} for cid in ids}, "interfaces": {"ok": True},
             "assembly": {"partViews": [{**proof, "angles": list(part_views.VIEWS), "id": cid} for cid in ids]},
             "sheets": {cid: {"sha256": "drawn"} for cid in ids}, "modulePlan": {"reviewMode": assembly_review.MODE}}
    scored = assemble.make_check(list(ids))(raw)
    scored["assessment"] = {"brief": {"status": "change"}}
    verdict = assembly_review.validate(raw, scored, lists, state=state)
    state.update(verdict=verdict, built=assembly_review.apply(state, verdict))
    assert not verdict["accept"] and verdict["issues"] == [issue]
    assert state["built"][optional]["review"]["accept"]
    assert state["built"][required]["review"]["corrections"] == [{"from": "mat", "what": issue["what"]}]
    assert list(assembly_review.requested(state, {})[0]) == [required]
    monkeypatch.setattr(assemble, "_max_rework", lambda: 1)
    assert assemble.judge_highpoly(state) == {"action": "revise", "selectedParts": [required]}
    assert len(assembly_review.breakdown(state)["suggestions"]) == 1


def test_pending_issues_cannot_disappear_behind_a_single_score():
    verdict = {
        "visualPass": True, "missing": [], "issues": [],
        "parts": {"id": {"visualPass": True, "seen": 1, "score": 9.7, "features": "N"}},
        "score": 9.8,
        "grades": dict.fromkeys(assembly_review.AXES, 9.7),
    }
    lists = {"id": [{"id": "d1", "kind": "shape", "text": "connector"}]}
    with pytest.raises(ValueError, match="concrete issue"):
        assembly_review.validate(verdict, assemble.make_check(["id"])(verdict), lists)
    verdict["parts"]["id"]["features"] = "Y"
    v = assembly_review.validate(verdict, assemble.make_check(["id"])(verdict), lists)
    state = {
        "order": ["id"],
        "built": {"id": {"sha256": "current", "checks": {"ok": False, "issues": ["bad winding"]}}},
    }
    rows = assembly_review.apply(state, v)
    assert not rows["id"]["review"]["accept"] and not v["accept"] and v["issues"][0]["what"] == "bad winding"


def test_profile_edits_replace_only_the_conflicting_setting():
    initial = ["box", "skin", 0, 0, 0, 20, 30, 10, {"mirror": "x", "cut": 8, "bevel": 6}]
    changed = worker._edit_fields(initial, {"bevelEnds": [0, 9], "corners": [50, 0, 0, 12]})
    assert changed[-1] == {"bevelEnds": [0, 9], "corners": [50, 0, 0, 12], "mirror": "x"}
    assert worker._edit_fields(changed, {"bevel": 6, "cut": 8}) == initial
    assert initial[-1]["bevel"] == 6
    assert worker._profile_options([*initial[:-1], {"bevel": 4, "bevelEnds": [0, 5]}])[-1] == {"bevelEnds": [0, 5]}


def test_revision_sees_failed_assembly_and_prior_unit_once(tmp_path, monkeypatch):
    state, jobs = _jobs(tmp_path, monkeypatch)
    unit, compare = tmp_path / "unit.png", tmp_path / "compare.png"
    for p in (unit, compare):
        Image.new("RGB", (64, 64)).save(p)
    state.update(
        renders={"compare": str(compare)},
        reviewRound=1,
        rebuild=["case", "cover"],
        buildFrom="shape",
        built={k: {"renders": {"sheet": str(unit)}} for k in ("case", "cover")},
    )
    (job,) = plan.part_children(state)
    files = worker._sources_for_cli(job["input"], ["case", "cover"])
    assert files["assembly_comparison.png"] == compare
    assert list(files.values()).count(unit) == 1
    assert "assemblyComparison" not in jobs[0]["input"] and "circled_1.png" not in files
    (job,) = plan.part_children({**state, "circled": [str(unit), str(compare)]})
    files = worker._sources_for_cli(job["input"], ["case", "cover"])
    assert (files["circled_1.png"], files["circled_2.png"]) == (unit, compare)


def test_a_worker_of_many_modules_sees_the_picture_of_each(tmp_path):
    pictures = [tmp_path / f"{number}.png" for number in range(24)]
    for path in pictures:
        path.touch()
    members = {f"m{number}": {"component": {"cropPath": str(crop)}, "previous": {"renders": {"sheet": str(last)}}}
               for number, (crop, last) in enumerate(zip(pictures[::2], pictures[1::2]))}
    files = worker._sources_for_cli({"conceptPath": str(tmp_path / "concept.png"), "members": members}, list(members))
    assert set(files.values()) == {tmp_path / "concept.png", *pictures}


def test_the_worker_of_a_module_sees_what_the_person_gave_besides(tmp_path, monkeypatch):
    state, _ = _jobs(tmp_path, monkeypatch)
    state["pictures"] = given = given_pictures(tmp_path)
    job = plan.part_children(state)[0]["input"]
    solids = [["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 3}]]
    agent = install_cli(monkeypatch, [json.dumps({"members": {"case": solids, "cover": solids}})] * 2)
    with run_context(Store(tmp_path / "catalog"), program="codex"):
        job.update(worker.module_shape(job))
        assert_shown(agent.calls[-1], given)
        # In the next round there is a picture of the round before as well.
        sheet = tmp_path / "round1.png"
        Image.new("RGB", (64, 64), "red").save(sheet)
        worker.module_shape({**job, "previews": {"sheet": str(sheet)}})
    assert_shown(agent.calls[-1], given)
    assert "previous_preview.png" in agent.calls[-1]["files"]


def test_surface_only_edits_keep_original_form_and_reject_unused_paint():
    state = {
        "members": {
            "a": {
                "component": {},
                "contract": {"bounds": {"sizeYUp": [1, 1, 2]}},
                "start": "mat",
                "assemblyRevision": 1,
                "previous": {"checks": {"ok": True}},
            }
        },
        "design": {"palette": {"skin": ["112233", 0.5, 0.2], "cap": ["345678", 0.4, 0.2]}},
    }
    ops = [["box", "skin", 0, 0, 0, 50, 50, 50]]

    def revised(fields):
        return worker._validate_answer({"patches": {"a": {"edit": {"0": fields}}}}, state, ["a"], {"a": ops})

    for bad in ({"cap": "cap", "h": 90}, {"cap": "unknown"}, {"rim": "cap"}, {"n": 32}):
        with pytest.raises(ValueError, match="finishOnly|surface edit"):
            revised(bad)
    assert revised({"cap": "cap"})["a"]["solids"] == [[*ops[0], {"cap": "cap"}]]
    assert len(ops[0]) == 8


def test_multiple_bad_operations_use_one_local_repair():
    state = {
        "members": {"cover": {"component": {}, "contract": {"bounds": {"sizeYUp": [1, 1, 1]}}}},
        "design": {"palette": {"skin": ["445566", 0.6, 0.3, {}]}},
    }
    box = ["box", "skin", 0, 0, 0, 10, 10, 10]
    bad = [[*box, {"cut": 99}], box, [*box, {"n": 2}]]
    with pytest.raises(Repair) as got:
        worker._validate_answer({"members": {"cover": bad}}, state, ["cover"], {})
    with pytest.raises(ValueError):
        got.value.check({"repair": {"cover": {"0": box}}})
    fixed = {"0": [*box[:2], -20, *box[3:]], "2": [*box[:2], 20, *box[3:]]}
    result = got.value.check({"repair": {"cover": fixed}})
    assert result["cover"]["solids"] == [fixed["0"], box, fixed["2"]]
    assert bad[0][-1] == {"cut": 99}
