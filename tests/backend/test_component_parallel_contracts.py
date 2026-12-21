"""Tests for per-component contract derivation, repeated-component collapsing, interfaces, and budget sharing."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_daemon import component_contracts
from core_daemon.store import Problem

from _component_parallel_helpers import make_manifest


def test_repeated_instances_share_texture_area_but_each_cost_triangles():
    def allocate(count):
        items = [{"bounds": {"sizeYUp": [1, 1, 1]}, "placements": [{}] * count},
                 {"bounds": {"sizeYUp": [8, 6, 4]}, "placements": [{}]},
                 {"bounds": {"sizeYUp": [1, 1, 1]}, "placements": [{}], "_explicitTextureBudgetPx": 1024}]
        component_contracts._allocate_budgets(items, overall_budget=100000, category="prop",
                                              platform="pc", budgets_data={})
        return [p["budget"] for p in items]

    one, many = allocate(1), allocate(20)
    assert [p["textureBudgetPx"] for p in one] == [p["textureBudgetPx"] for p in many] == [512, 2048, 1024]
    assert many[0]["totalInstanceTriangles"] == many[0]["triangleBudget"] * 20
    assert many[0]["triangleBudget"] < one[0]["triangleBudget"]


def test_repeated_components_collapse_into_single_contract_with_placements(tmp_path: Path) -> None:
    manifest = make_manifest(
        "am_contract_0001",
        tmp_path,
        [
            {
                "id": "keep",
                "label": "Central Keep",
                "centerYUp": [0.0, 0.5, 0.0],
                "sizeYUp": [1.0, 1.0, 1.0],
                "material": "ice_brick",
                "palette": ["#dceeff", "#8eb8d9"],
            },
            {
                "id": "turret",
                "label": "Corner Turret",
                "centerYUp": [-0.6, 0.5, -0.6],
                "sizeYUp": [0.3, 0.9, 0.3],
                "placements": [
                    {"id": "turret_nw", "centerYUp": [-0.6, 0.5, -0.6], "rotationYDeg": 0},
                    {"id": "turret_ne", "centerYUp": [0.6, 0.5, -0.6], "rotationYDeg": 90},
                    {"id": "turret_se", "centerYUp": [0.6, 0.5, 0.6], "rotationYDeg": 180},
                    {"id": "turret_sw", "centerYUp": [-0.6, 0.5, 0.6], "rotationYDeg": 270},
                ],
            },
            {
                "id": "railgun_l",
                "label": "Left Railgun",
                "centerYUp": [-0.7, 0.7, 0.0],
                "sizeYUp": [0.25, 0.2, 0.6],
            },
            {
                "id": "railgun_r",
                "label": "Right Railgun",
                "mirrorOf": "railgun_l",
                "centerYUp": [0.7, 0.7, 0.0],
                "sizeYUp": [0.25, 0.2, 0.6],
            },
            {
                "id": "banner_1",
                "label": "Wall Banner",
                "centerYUp": [0.0, 0.8, 0.55],
                "sizeYUp": [0.15, 0.4, 0.05],
            },
            {
                "id": "banner_2",
                "label": "East Banner",
                "instanceOf": "banner_1",
                "centerYUp": [0.55, 0.8, 0.0],
                "sizeYUp": [0.15, 0.4, 0.05],
                "rotationYDeg": 90.0,
            },
        ],
        overall_budget=20000,
    )

    # 4 unique components (keep, turret, railgun_l, banner_1), 9 total placed instances
    assert manifest["uniqueComponentCount"] == 4
    assert manifest["totalInstanceCount"] == 9
    assert sorted(manifest["repeatedComponents"]) == ["banner_1", "railgun_l", "turret"]

    by_id = {c["id"]: c for c in manifest["components"]}
    assert set(by_id) == {"keep", "turret", "railgun_l", "banner_1"}
    assert len(by_id["turret"]["placements"]) == 4
    assert [p["rotationYDeg"] for p in by_id["turret"]["placements"]] == [0.0, 90.0, 180.0, 270.0]

    # Mirror & instance_of collapsed onto donor placements with correct mirrorX flag
    assert [p["id"] for p in by_id["railgun_l"]["placements"]] == ["railgun_l", "railgun_r"]
    assert by_id["railgun_l"]["placements"][0]["mirrorX"] is False
    assert by_id["railgun_l"]["placements"][1]["mirrorX"] is True

    assert [p["id"] for p in by_id["banner_1"]["placements"]] == ["banner_1", "banner_2"]
    assert by_id["banner_1"]["placements"][1]["mirrorX"] is False
    assert by_id["banner_1"]["placements"][1]["rotationYDeg"] == 90.0

    # Budget shares account for instance count and stay positive
    for comp in manifest["components"]:
        b = comp["budget"]
        assert b["triangleBudget"] >= 500
        assert b["instanceCount"] == len(comp["placements"])
        assert b["totalInstanceTriangles"] == b["triangleBudget"] * b["instanceCount"]
        assert b["textureBudgetPx"] in (512, 1024, 2048)

    # Contract persistence strips host paths (`sourceSheetPath`)
    job_dir = tmp_path / "job"
    mp = component_contracts.write_component_contracts(job_dir, manifest)
    assert mp.is_file()
    for cid in by_id:
        cfile = job_dir / "contracts" / f"{cid}.json"
        assert cfile.is_file()
        loaded = json.loads(cfile.read_text(encoding="utf-8"))
        assert "sourceSheetPath" not in loaded
        assert loaded["scale"]["units"] == "metres"
        assert loaded["bounds"]["bboxMinYUp"] and loaded["bounds"]["bboxMaxYUp"]


def test_declared_reciprocal_and_derived_interfaces_with_joints(tmp_path: Path) -> None:
    manifest = make_manifest(
        "am_contract_0002",
        tmp_path,
        [
            {
                "id": "hull",
                "centerYUp": [0.0, 0.25, 0.0],
                "sizeYUp": [1.0, 0.5, 1.0],
            },
            {
                "id": "hatch",
                "centerYUp": [0.0, 0.55, 0.0],
                "sizeYUp": [0.4, 0.1, 0.4],
                "interfaces": [
                    {
                        "neighbourId": "hull",
                        "attachPointYUp": [0.0, 0.5, 0.0],
                        "attachNormalYUp": [0.0, -1.0, 0.0],
                        "matingShape": "flange",
                        "matingSizeM": [0.4, 0.4],
                        "clearanceToleranceM": 0.004,
                        "joint": {
                            "type": "hinge",
                            "parent": "hull",
                            "axis": "X",
                            "range": [-10, 95],
                            "origin": [0.0, 0.5, -0.2],
                        },
                    }
                ],
            },
            {
                "id": "skid",
                "centerYUp": [0.0, 0.0, 0.65],
                "sizeYUp": [0.8, 0.2, 0.3],
            },
        ],
    )
    by_id = {c["id"]: c for c in manifest["components"]}

    # Hatch's explicit interface carries the validated joint spec
    hatch_if = next(i for i in by_id["hatch"]["interfaces"] if i["neighbourId"] == "hull")
    assert hatch_if["matingShape"] == "flange"
    assert hatch_if["clearanceToleranceM"] == 0.004
    assert hatch_if["joint"]["type"] == "hinge"
    assert hatch_if["joint"]["axis"] == "X"
    assert hatch_if["joint"]["range"] == [-10.0, 95.0]

    # Hull received reciprocal declared interface with flipped normal
    hull_to_hatch = next(i for i in by_id["hull"]["interfaces"] if i["neighbourId"] == "hatch")
    assert hull_to_hatch["source"] == "reciprocal_declared"
    assert hull_to_hatch["attachNormalYUp"] == [0.0, 1.0, 0.0]
    assert hull_to_hatch["matingShape"] == "flange"

    # Skid <-> hull touching bounds auto-derived
    hull_to_skid = next(i for i in by_id["hull"]["interfaces"] if i["neighbourId"] == "skid")
    assert hull_to_skid["source"] == "derived_bounds"
    assert manifest["metrics"]["totalInterfaces"] == 2
    assert manifest["metrics"]["totalJoints"] == 1


def test_invalid_joint_range_raises_problem(tmp_path: Path) -> None:
    with pytest.raises(Problem):
        make_manifest(
            "am_contract_0003",
            tmp_path,
            [
                {"id": "a", "centerYUp": [0.0, 0.5, 0.0]},
                {
                    "id": "b",
                    "centerYUp": [0.5, 0.5, 0.0],
                    "interfaces": [
                        {
                            "neighbourId": "a",
                            "attachPointYUp": [0.25, 0.5, 0.0],
                            "attachNormalYUp": [-1.0, 0.0, 0.0],
                            "matingShape": "planar",
                            "matingSizeM": [0.2, 0.2],
                            "joint": {"type": "hinge", "axis": "X", "range": [10, 45]},
                        }
                    ],
                },
            ],
        )


def test_declared_interface_missing_geometry_or_unknown_mating_shape_raises_problem(tmp_path: Path) -> None:
    with pytest.raises(Problem):
        make_manifest(
            "am_contract_0004",
            tmp_path,
            [
                {"id": "a", "centerYUp": [0.0, 0.5, 0.0]},
                {"id": "b", "centerYUp": [0.5, 0.5, 0.0], "interfaces": [{"neighbourId": "a"}]},
            ],
        )
    # Snake-case spelling inside camelCase component_set JSON spec is rejected (single canonical spelling only).
    with pytest.raises(Problem):
        make_manifest(
            "am_contract_0004b",
            tmp_path,
            [
                {"id": "a", "centerYUp": [0.0, 0.5, 0.0]},
                {
                    "id": "b",
                    "centerYUp": [0.5, 0.5, 0.0],
                    "interfaces": [
                        {
                            "neighbour_id": "a",
                            "attach_point_y_up": [0.25, 0.5, 0.0],
                            "attach_normal_y_up": [-1.0, 0.0, 0.0],
                            "mating_shape": "planar",
                            "mating_size_m": [0.2, 0.2],
                        }
                    ],
                },
            ],
        )
    with pytest.raises(Problem):
        make_manifest(
            "am_contract_0005",
            tmp_path,
            [
                {"id": "a", "centerYUp": [0.0, 0.5, 0.0]},
                {
                    "id": "b",
                    "centerYUp": [0.5, 0.5, 0.0],
                    "interfaces": [
                        {
                            "neighbourId": "a",
                            "attachPointYUp": [0.25, 0.5, 0.0],
                            "attachNormalYUp": [-1.0, 0.0, 0.0],
                            "matingShape": "bogus_shape",
                            "matingSizeM": [0.2, 0.2],
                        }
                    ],
                },
            ],
        )


def test_collect_component_output_requires_structured_result_json(tmp_path: Path) -> None:
    import json
    from core_daemon import component_parallel
    from core_daemon.store import Store
    from glb_fixture import sample_glb

    store = Store(tmp_path / "store")
    work = tmp_path / "work"
    work.mkdir()
    # Presence of output.glb, another .glb, or prose mentioning an asset ID is NOT accepted without component_result.json.
    glb = work / "output.glb"
    glb.write_bytes(sample_glb())
    with pytest.raises(Problem) as missing_err:
        component_parallel._collect_component_output(
            store,
            job_id="am_test_01",
            component_id="turret_01",
            work_dir=work,
            output_text="Finished building glb-1234567890ab in output.glb",
        )
    assert missing_err.value.status == 422
    assert "turret_01" in str(missing_err.value)

    # Non-canonical camelCase glbPath is rejected; only canonical snake_case glb_path / asset_id are accepted.
    (work / "component_result.json").write_text(json.dumps({"glbPath": str(glb)}), encoding="utf-8")
    with pytest.raises(Problem) as wrong_case_err:
        component_parallel._collect_component_output(
            store,
            job_id="am_test_01",
            component_id="turret_01",
            work_dir=work,
            output_text="",
        )
    assert wrong_case_err.value.status == 422

    # Structured component_result.json with canonical glb_path is accepted cleanly.
    (work / "component_result.json").write_text(json.dumps({"glb_path": str(glb)}), encoding="utf-8")
    aid, persisted, sha = component_parallel._collect_component_output(
        store,
        job_id="am_test_01",
        component_id="turret_01",
        work_dir=work,
        output_text="",
    )
    assert aid.startswith("glb-") and persisted.is_file() and sha
