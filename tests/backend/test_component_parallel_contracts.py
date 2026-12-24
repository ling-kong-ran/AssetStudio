"""Tests for per-component contract derivation, repeated-component collapsing, interfaces, and budget sharing."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_daemon import component_contracts, component_parallel
from core_daemon.store import Problem, Store

from _component_parallel_helpers import make_manifest
from glb_fixture import sample_glb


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
    corners = {"turret_nw": (-0.6, -0.6), "turret_ne": (0.6, -0.6), "turret_se": (0.6, 0.6), "turret_sw": (-0.6, 0.6)}
    manifest = make_manifest(
        "am_contract_0001",
        tmp_path,
        [
            {"id": "keep", "centerYUp": [0.0, 0.5, 0.0], "sizeYUp": [1.0, 1.0, 1.0]},
            {
                "id": "turret", "centerYUp": [-0.6, 0.5, -0.6], "sizeYUp": [0.3, 0.9, 0.3],
                "placements": [
                    {"id": pid, "centerYUp": [x, 0.5, z], "rotationYDeg": 90 * i}
                    for i, (pid, (x, z)) in enumerate(corners.items())
                ],
            },
            {"id": "railgun_l", "centerYUp": [-0.7, 0.7, 0.0], "sizeYUp": [0.25, 0.2, 0.6]},
            {"id": "railgun_r", "mirrorOf": "railgun_l", "centerYUp": [0.7, 0.7, 0.0], "sizeYUp": [0.25, 0.2, 0.6]},
            {"id": "banner_1", "centerYUp": [0.0, 0.8, 0.55], "sizeYUp": [0.15, 0.4, 0.05]},
            {
                "id": "banner_2", "instanceOf": "banner_1", "centerYUp": [0.55, 0.8, 0.0], "sizeYUp": [0.15, 0.4, 0.05],
                "rotationYDeg": 90.0,
            },
        ],
        overall_budget=20000,
    )

    assert manifest["uniqueComponentCount"] == 4 and manifest["totalInstanceCount"] == 9
    assert sorted(manifest["repeatedComponents"]) == ["banner_1", "railgun_l", "turret"]
    placed = {
        c["id"]: [(p["id"], p["mirrorX"], p["rotationYDeg"]) for p in c["placements"]] for c in manifest["components"]
    }
    # Copies become placements of the component they repeat; only a mirrored copy is flipped.
    assert placed == {
        "keep": [("keep", False, 0.0)],
        "turret": [(pid, False, 90.0 * i) for i, pid in enumerate(corners)],
        "railgun_l": [("railgun_l", False, 0.0), ("railgun_r", True, 0.0)],
        "banner_1": [("banner_1", False, 0.0), ("banner_2", False, 90.0)],
    }
    for comp in manifest["components"]:
        budget = comp["budget"]
        assert budget["triangleBudget"] >= 500, comp["id"]
        assert budget["instanceCount"] == len(comp["placements"]), comp["id"]
        assert budget["totalInstanceTriangles"] == budget["triangleBudget"] * budget["instanceCount"], comp["id"]

    # The files handed to the runs carry no host path.
    job_dir = tmp_path / "job"
    assert component_contracts.write_component_contracts(job_dir, manifest).is_file()
    for cid in placed:
        contract = json.loads((job_dir / "contracts" / f"{cid}.json").read_text(encoding="utf-8"))
        assert "sourceSheetPath" not in contract
        assert contract["scale"]["units"] == "metres"
        assert contract["bounds"]["bboxMinYUp"] and contract["bounds"]["bboxMaxYUp"]


def _hinged(**changes) -> dict:
    """A complete declared interface with a joint, before `changes`; None removes a field."""
    interface = {
        "neighbourId": "hull",
        "attachPointYUp": [0.0, 0.5, 0.0],
        "attachNormalYUp": [0.0, -1.0, 0.0],
        "matingShape": "flange",
        "matingSizeM": [0.4, 0.4],
        "clearanceToleranceM": 0.004,
        "joint": {"type": "hinge", "parent": "hull", "axis": "X", "range": [-10, 95], "origin": [0.0, 0.5, -0.2]},
        **changes,
    }
    return {key: value for key, value in interface.items() if value is not None}


def _hull_and_hatch(tmp_path: Path, interface: dict) -> dict:
    return make_manifest(
        "am_contract_0002",
        tmp_path,
        [
            {"id": "hull", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {"id": "hatch", "centerYUp": [0.0, 0.55, 0.0], "sizeYUp": [0.4, 0.1, 0.4], "interfaces": [interface]},
            {"id": "skid", "centerYUp": [0.0, 0.0, 0.65], "sizeYUp": [0.8, 0.2, 0.3]},
        ],
    )


def test_declared_reciprocal_and_derived_interfaces_with_joints(tmp_path: Path) -> None:
    manifest = _hull_and_hatch(tmp_path, _hinged())
    interfaces = {
        (c["id"], i["neighbourId"]): i for c in manifest["components"] for i in c["interfaces"]
    }

    declared = interfaces["hatch", "hull"]
    assert declared["matingShape"] == "flange" and declared["clearanceToleranceM"] == 0.004
    joint = declared["joint"]
    assert (joint["type"], joint["axis"], joint["range"]) == ("hinge", "X", [-10.0, 95.0])

    # The hull receives the same seam with the normal flipped.
    reciprocal = interfaces["hull", "hatch"]
    assert reciprocal["source"] == "reciprocal_declared"
    assert reciprocal["attachNormalYUp"] == [0.0, 1.0, 0.0] and reciprocal["matingShape"] == "flange"

    # The skid only touches the hull, so that seam is derived.
    assert interfaces["hull", "skid"]["source"] == "derived_bounds"
    assert manifest["metrics"]["totalInterfaces"] == 2 and manifest["metrics"]["totalJoints"] == 1


@pytest.mark.parametrize(
    "interface, field",
    [
        pytest.param(_hinged(joint={"type": "hinge", "axis": "X", "range": [10, 45]}), "range", id="range_without_zero"),
        pytest.param({"neighbourId": "hull"}, "attach_point_y_up", id="missing_geometry"),
        pytest.param(_hinged(matingShape="bogus_shape"), "mating_shape", id="unknown_mating_shape"),
        # The component set is camelCase; a second spelling of a key is not read.
        pytest.param(_hinged(neighbourId=None, neighbour_id="hull"), "neighbour_id", id="snake_case_neighbour"),
        pytest.param(_hinged(attachPointYUp=None, attach_point_y_up=[0, 0.5, 0]), "attach_point_y_up", id="snake_case_point"),
        pytest.param(_hinged(matingShape=None, mating_shape="flange"), "mating_shape", id="snake_case_shape"),
    ],
)
def test_invalid_declared_interface_is_refused(tmp_path: Path, interface: dict, field: str) -> None:
    with pytest.raises(Problem, match=field):
        _hull_and_hatch(tmp_path, interface)


def test_collect_component_output_requires_structured_result_json(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    work = tmp_path / "work"
    work.mkdir()
    glb = work / "output.glb"
    glb.write_bytes(sample_glb())

    def collect(output_text: str = ""):
        return component_parallel._collect_component_output(
            store, job_id="am_test_01", component_id="turret_01", work_dir=work, output_text=output_text
        )

    # A GLB in the folder or prose that mentions an asset id is not a result.
    with pytest.raises(Problem, match="turret_01") as missing:
        collect("Finished building glb-1234567890ab in output.glb")
    assert missing.value.status == 422

    result = work / "component_result.json"
    result.write_text(json.dumps({"glbPath": str(glb)}), encoding="utf-8")
    with pytest.raises(Problem) as wrong_key:
        collect()
    assert wrong_key.value.status == 422

    result.write_text(json.dumps({"glb_path": str(glb)}), encoding="utf-8")
    asset_id, persisted, sha = collect()
    assert asset_id.startswith("glb-") and persisted.is_file() and sha
