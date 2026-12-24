"""Coarse scheduling, independent pivot preservation and local operation edits."""

import json
from pathlib import Path

import numpy as np
import pytest
from _workflow_model3d_helpers import FakeStore, install_cli, run_context
from PIL import Image

from core_daemon.ai import programs
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.workflow.model3d import agent_step, module_plan, plan, sheets
from core_daemon.workflow.model3d import module_build as worker
from core_daemon.workflow.model3d.deliver_steps import _measure_glb_mesh_stats


def test_sparse_reference_outline_keeps_notches_and_voids(monkeypatch):
    from core_daemon.workflow.model3d import blockout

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
    assert "notches" in module_plan.lead_request(6, None, result)
    mask[:, 90:110] = False
    assert module_plan.reference_outline(image) is None
    assert module_plan.reference_outline(Image.new("RGB", (40, 40))) is None


def _plan():
    return {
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
                    ],
                    [
                        "cover",
                        "Top cover",
                        "Hinged on back",
                        ["lid"],
                        "skin",
                        [[0, 2.1, 0, 3.9, 0.2, 1.9, 0, [0.2, 0.08, 0.8, 0.21]]],
                        {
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
                        [f"motor_{i}", "Assembly", "Drive", ["coupler"], "skin", [[i - 1, 1, -2, 1, 2, 1, 0]]]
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


def test_flat_layout_preserves_inventory_boxes_and_motion():
    raw = _flat()
    data, design = module_plan.expand(module_plan.grouped(raw))
    assert plan.check_split(data) == plan.check_split(module_plan.expand(_plan())[0])
    assert design["titles"] == raw["groups"]
    pose = raw["layout"]["motor_0"]["poses"][0]
    pose[6:] = [32, -18, 5]
    data, _ = module_plan.expand(module_plan.grouped(raw))
    p = plan.check_split(data)["parts"][2]["placements"][0]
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
    broken = original.replace(']],"joint":', '],"joint":')
    assert original != broken
    cli = install_cli(monkeypatch, [broken])
    with run_context(FakeStore(tmp_path)):
        recovered = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, "")
    assert recovered["parts"] == plan.check_split(module_plan.expand(module_plan.grouped(raw))[0])["parts"]
    assert len(cli.calls) == 1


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
        result = plan._module_split({"assetType": "rigid_assembly"}, {"concept.png": image}, "")
    assert result["parts"] == plan.check_split(module_plan.expand(_plan())[0])["parts"]
    assert len(cli.calls) == 2
    retry = cli.calls[1]["instruction"]
    assert 'nonexistent' in retry and 'ghost' in retry and 'replacements' in retry
    assert 'satin alloy' not in retry and 'targetLength' in retry


def test_split_partial_correction_is_id_bound_and_validates_the_combination():
    raw = _plan()
    rows = raw["modules"]["housing"]["members"]
    rows[1][5][0][0] = 900
    def verify(answer):
        return plan.check_split(module_plan.expand(answer)[0])
    retry = module_plan.repair_rows(raw, verify, "bounds")
    assert retry is not None
    fixed = _plan()["modules"]["housing"]["members"][1]
    for reply in (
        {"replacements": {"case": fixed}}, {"replacements": {"cover": rows[0]}},
        {"replacements": {"cover": fixed}, "modules": {}},
        {"replacements": {"cover": rows[1]}},
    ):
        with pytest.raises(ValueError):
            retry.validate(reply)
    assert retry.validate({"replacements": {"cover": fixed}}) == verify(_plan())
    assert rows[1][5][0][0] == 900
    rows[1][0] = "Case"
    assert module_plan.repair_rows(raw, verify, "duplicate") is None
    assert module_plan.repair_rows(_plan(), verify, "global") is None


def _jobs(tmp_path, monkeypatch):
    concept = tmp_path / "concept.png"
    Image.new("RGB", (128, 128), (130, 106, 64)).save(concept)
    state = {"inputKind": "concept", "assetType": "rigid_assembly", "cli": "codex", "conceptPath": str(concept)}
    planner = install_cli(monkeypatch, [json.dumps(_plan()), json.dumps({"details": {}, "missing": {}})])
    with run_context(FakeStore(tmp_path)):
        state.update(plan.split(state))
        from core_daemon.workflow.model3d.state import merge

        for step in (sheets.wait_sheets, plan.contract):
            delta = step(state)
            delta["components"] = merge(state["components"], delta["components"])
            state.update(delta)
        jobs = plan.part_children(state)
    assert len(jobs) == 4 and all(j["graph"] == "module" for j in jobs)
    assert len(planner.calls) == 2
    assert all(s["source"] == "module_context" and not s.get("approved") for s in state["sheets"].values())
    return state, jobs


def test_mirrored_detail_repair_preserves_exterior_and_master(tmp_path):
    from core_daemon.solid_surfaces import validate_palette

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
        report = worker._check_member(draft, row, "pc")
        assert not report["ok"]
        new = worker._repair_parting_lines(state, "a", draft, report)
        assert new and new["checks"]["ok"] and new["triangles"] == draft["triangles"]
        assert new["partingLineRepair"]["indices"] == [0]
        assert new["constructionPath"] != draft["constructionPath"]
        assert Path(draft["constructionPath"]).read_bytes() == original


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
    from core_daemon.workflow.model3d import blockout

    fg = np.zeros((100, 100), bool)
    fg[10:90, 10:90] = True
    monkeypatch.setattr(blockout, "concept_mask", lambda image: (fg, None))

    def ready(boxes):
        rows = [{"details": ["a", "b", "c"], "placements": [{"imageBox": b}]} for b in boxes]
        return module_plan.inventory_complete(module_plan.inventory_coverage(rows, None))

    assert not ready([[0, 0, 1, 1]])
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


def test_legacy_closed_assembly_moving_pivot_and_local_repair(tmp_path, monkeypatch):
    _, jobs = _jobs(tmp_path, monkeypatch)
    state = jobs[0]["input"]
    state["design"].pop("reviewMode")  # A pre-consolidation checkpoint.
    case = ["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 3, "rim": "edge"}]
    cover = ["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 5}]
    ok = {"score": 9.2, "features": "YY", "issues": []}
    revise = {"score": 6.1, "features": "NY", "issues": [{"from": "shape", "what": "use an inset corner"}]}
    agent = install_cli(
        monkeypatch,
        [
            json.dumps({"members": {"case": [case], "cover": [cover]}}),
            json.dumps({"members": {"case": ok, "cover": revise}}),
            json.dumps({"patches": {"cover": {"replace": {"0": [*cover[:-1], {"cut": 12}]}}}}),
            json.dumps({"members": {"cover": ok}}),
        ],
    )
    monkeypatch.setattr(programs, "another", lambda store, cli: cli)
    with run_context(FakeStore(tmp_path)) as ctx:
        for step in (worker.module_shape, worker.module_maps, worker.module_check, worker.module_review):
            ctx.node_id = step.__name__
            state.update(step(state))
        original = state["drafts"]["case"]
        assert original["checks"]["ok"], original["checks"]["issues"]
        assert list(state["corrections"]) == ["cover"]
        for step in (worker.module_shape, worker.module_maps, worker.module_check, worker.module_review):
            ctx.node_id = step.__name__
            state.update(step(state))
    assert len(agent.calls) == 4 and all(call["cli"] == "codex" for call in agent.calls)
    assert worker.route_module_review(state) == "__end__"
    assert worker.module_output(state)["parts"]["case"] == original
    assert state["best"]["cover"]["attempts"] == 2
    assert state["best"]["cover"]["checks"]["ok"]
    path = Path(state["previews"]["glbPath"])
    assert _measure_glb_mesh_stats(path)["quadRatio"] == 1
    doc = _load_glb(path)
    nodes = {n["name"]: n for n in doc.gltf["nodes"]}
    np.testing.assert_allclose(nodes["cover_1"]["translation"], [0, 2, -0.95])
    assert len(nodes) == 2
    for mesh in doc.gltf["meshes"]:
        for prim in mesh["primitives"]:
            t = _read_accessor(doc, prim["attributes"]["TANGENT"], "VEC4")
            np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1e-6)


@pytest.mark.parametrize(
    "edit", [{"remove": [-1]}, {"remove": [0], "replace": {"0": []}}, {"add": {}}, {"replace": {}}]
)
def test_bad_repairs_never_modify_the_old_artifact(edit):
    with pytest.raises(ValueError):
        worker._changes([[1]], edit)


def test_revision_uses_indexed_deltas_with_no_competing_creation_request():
    members = {p["id"]: {"component": p} for p in plan.check_split(module_plan.expand(_plan())[0])["parts"]}
    state = {"members": members, "moduleId": "housing", "design": _plan(), "layout": {}, "camera": {}}
    old = [["box", "skin", i, 0, 0, 1, 1, 1] for i in range(4)]
    request = worker._instructions(state, ["case"], {"case": old})
    assert 'Output {"members"' not in request and "Return only patches" in request
    assert '"previous":{"case":{"0":' in request
    assert 'Output {"members"' in worker._instructions(state, ["case"], {})
    mixed = worker._instructions(state, ["case", "cover"], {"case": old})
    assert "absent from previous" in mixed and 'Output {"members"' in mixed
    edited = worker._changes(old, {"edit": {"0, 2,3": {"finish": "edge"}}})
    assert [row[1] for row in edited] == ["edge", "skin", "edge", "edge"]
    assert all(row[1] == "skin" for row in old)
    for patch in [
        {"edit": {"0,1": {"w": 2}, "1": {"h": 3}}},
        {"edit": {"0,1": {"w": 2}}, "remove": [1]},
        {"edit": {"0,,2": {"w": 2}}},
        {"edit": {"3,4": {"w": 2}}},
    ]:
        with pytest.raises(ValueError):
            worker._changes(old, patch)


def test_one_representative_unit_preserves_other_world_instances_and_joint_pivots(tmp_path):
    from copy import deepcopy

    from core_daemon.workflow.model3d import assemble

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
    from core_daemon.workflow.model3d import module_lods as lod

    recipe = {
        "solids": [
            ["box", "body", 0, 0, 0, 100, 80, 90, {"bevel": 2, "rim": "edge"}],
            ["cylinder", "metal", 0, 40, 0, 55, 20, 55, {"n": 32}],
        ],
        "size": [1, 1, 1],
        "target": 400,
    }
    before = lod.detail_shells(recipe)
    recipe["target"] = lod._count(before) - 4
    fitted = lod.fit_budget(recipe)
    after = lod.detail_shells(json.loads(json.dumps(fitted)))
    assert lod._count(after) <= recipe["target"]
    assert [(s.source, set(s.finishes)) for s in after] == [(s.source, set(s.finishes)) for s in before]


def test_local_edit_retains_other_operations_and_updates_dependencies():
    prior = [
        ["box", "a", 0, 0, 0, 40, 10, 40],
        ["box", "a", 0, 0, 0, 100, 20, 100, {"cut": 5, "bevel": 1}],
        ["box", "b", 0, 3, 0, 10, 10, 10, {"scatter": {"on": 1, "count": 5}}],
    ]
    saved = json.dumps(prior)
    patch = worker._changes(prior, {"edit": {"1": {"cy": 4, "bevel": None, "taper": [90, 75], "finish": "b"}}})
    assert patch[0] == prior[0] and patch[2] == prior[2]
    assert patch[1] == ["box", "b", 0, 4, 0, 100, 20, 100, {"cut": 5, "taper": [90, 75]}]
    new = worker._changes(prior, {"remove": [0]})
    assert new[-1][-1]["scatter"]["on"] == 0
    assert saved == json.dumps(prior)
    for changes in (
        {"remove": [1]},
        {"edit": {"0": {"kind": "ring"}}},
        {"edit": {"1": {"cy": 5}}, "remove": [1]},
        {"edit": {"1": {"cx": 5}}, "replace": {"1": prior[0]}},
        {"edit": {"-1": {"cy": 1}}},
    ):
        with pytest.raises(ValueError):
            worker._changes(prior, changes)


def test_one_shared_review_preserves_independent_evidence_and_repair_scope(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import assemble, assembly_review

    root, jobs = _jobs(tmp_path, monkeypatch)
    state = jobs[0]["input"]
    assert state["design"]["reviewMode"] == assembly_review.MODE
    members = {cid: [["box", "skin", 0, 0, 0, 100, 100, 100, {"bevel": 3}]] for cid in state["members"]}
    result = {
        "parts": {
            "case": {"seen": 1, "score": 9.1, "features": "YY"},
            "cover": {"seen": 1, "score": 6.4, "features": "NY"},
        },
        "score": 7.4,
        "issues": [{"componentId": "cover", "from": "shape", "what": "needs relief", "kind": "opening"}],
        "grades": dict.fromkeys(assembly_review.AXES, 7.3),
    }
    agent = install_cli(monkeypatch, [json.dumps({"members": members}), json.dumps(result)])
    monkeypatch.setattr(programs, "another", lambda store, cli: cli)
    with run_context(FakeStore(tmp_path)) as ctx:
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
        assert assemble.judge_highpoly(root)["action"] == "approve"


def test_pending_issues_cannot_disappear_behind_a_single_score():
    from core_daemon.workflow.model3d import assemble, assembly_review

    verdict = {
        "parts": {"id": {"seen": 1, "score": 9.7, "features": "N"}},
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
    assert "assemblyComparison" not in jobs[0]["input"]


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
    bad = [[*box, {"cut": 99}], box, [*box, {"n": 700}]]
    with pytest.raises(agent_step.RepairAnswer) as got:
        worker._validate_answer({"members": {"cover": bad}}, state, ["cover"], {})
    with pytest.raises(ValueError):
        got.value.validate({"repair": {"cover": {"0": box}}})
    fixed = {"0": [*box[:2], -20, *box[3:]], "2": [*box[:2], 20, *box[3:]]}
    result = got.value.validate({"repair": {"cover": fixed}})
    assert result["cover"]["solids"] == [fixed["0"], box, fixed["2"]]
    assert bad[0][-1] == {"cut": 99}
