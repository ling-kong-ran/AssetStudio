"""Assembly of finished components: interface checks (gaps, intersections, joint limits), hand-over and targeted send-back."""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from core_daemon import agent_files, component_assembly, component_contracts, component_parallel_assembly
from core_daemon.component_contacts import _separation
from core_daemon.store import Problem

from _component_parallel_helpers import ParallelJob, make_box_glb, make_dummy_sheet, make_manifest


def test_derived_neighbours_keep_planned_space_but_still_check_actual_seams(tmp_path):
    box = make_box_glb(tmp_path / "box.glb", size=(1., 1., 1.))
    base = {"id": "base", "centerYUp": [0., 0., 0.], "sizeYUp": [1., 1., 1.]}
    top = {"id": "cap", "centerYUp": [0., 1.04, 0.], "sizeYUp": [1., 1., 1.]}
    glb = tmp_path / "model.glb"
    component_assembly.assemble_components([{**p, "path": str(box)} for p in [base, top]], glb)
    inf = {"neighbourId": "base", "source": "derived_bounds", "clearanceToleranceM": .005}
    manifest = {"components": [{"id": "base", "placements": [base]},
                               {"id": "cap", "placements": [top], "interfaces": [inf]}]}

    def inspect():
        return component_parallel_assembly.check_assembly_interfaces(glb, manifest, {"cap": "cap", "base": "base"})

    report = inspect()
    assert report["ok"] and not report["interfaceChecks"][0]["contactRequired"]
    assert report["interfaceChecks"][0]["gapM"] > .03
    top["centerYUp"][1] = 1.
    assert inspect()["sendBacks"][0]["nodes"] == ["cap", "base"]
    top["centerYUp"][1] = 1.04
    inf["source"] = "declared"
    assert not inspect()["ok"]


def test_measured_embedded_support_only_explains_a_derived_second_mount(tmp_path):
    box = make_box_glb(tmp_path / "block.glb", size=(1., 1., 1.))
    output = tmp_path / "display.glb"
    outer = {"id": "case", "centerYUp": [0., .5, 0.], "sizeYUp": [3., 1., 3.]}
    stand = {"id": "stand", "centerYUp": [0., 1., 0.], "sizeYUp": [2., 1., 2.]}
    item = {"id": "item", "centerYUp": [0., 2., 0.], "sizeYUp": [1., 1., 1.]}
    assumed = {"neighbourId": "case", "source": "derived_bounds"}
    plan = {**outer, "centerYUp": [0., .75, 0.], "sizeYUp": [3., 1.5, 3.]}
    rows = [{"id": "case", "placements": [outer], "plannedPlacements": [plan]},
            {"id": "stand", "placements": [stand], "embedIn": ["case"]},
            {"id": "item", "placements": [item], "plannedPlacements": [{**item, "centerYUp": [0., 2., 0.]}],
             "interfaces": [
                assumed, {"neighbourId": "stand", "source": "declared"}]}]
    manifest = {"physicalMounts": True, "components": rows, "targetLengthM": 3.}

    def required():
        component_assembly.assemble_components([{**p, "path": str(box)} for p in (outer, stand, item)], output)
        result = component_parallel_assembly.check_assembly_interfaces(output, manifest, {p["id"]: p["id"] for p in rows})
        pair = next(r for r in result["interfaceChecks"] if r["nodes"] == ["item", "case"])
        assert pair["gapM"] is None or pair["gapM"] > .4
        assert pair["contactRequired"] != pair["ok"]
        return pair["contactRequired"]

    assert not required()
    assumed["source"] = "declared"
    assert required()
    assumed["source"] = "derived_bounds"
    item["centerYUp"][1] += .15
    assert required()
    item["centerYUp"][1] -= .15
    rows[1]["embedIn"] = []
    assert required()


def test_required_seam_outside_nearby_list_is_not_cleared_by_a_shared_floor(tmp_path):
    box = make_box_glb(tmp_path / "box.glb", size=(1., 1., 1.))
    glb = tmp_path / "model.glb"
    floor = {"id": "floor", "centerYUp": [0, -0.5, 0], "sizeYUp": [4, 1, 2]}
    left = {"id": "left", "centerYUp": [-0.5, 0.5, 0], "sizeYUp": [1, 1, 1]}
    right = {**left, "id": "right", "centerYUp": [0.5, 0.5, 0]}
    parts = [floor, left, right]
    components = [{"id": p["id"], "placements": [p]} for p in parts]
    components[-1]["interfaces"] = [{"neighbourId": "left", "source": "derived_bounds"}]
    manifest = {"physicalMounts": True, "targetLengthM": 4., "components": components}
    for gap in (0.0, 0.07, 0.3):
        current = {**right, "centerYUp": [0.5 + gap, 0.5, 0]}
        component_assembly.assemble_components([{**p, "path": str(box)} for p in [floor, left, current]], glb)
        report = component_parallel_assembly.check_assembly_interfaces(glb, manifest, {p["id"]: p["id"] for p in parts})
        assert report["clearanceStatus"] == "ready" and len(report["clearanceGroups"]) == 1
        row = report["interfaceChecks"][0]
        assert row["contactRequired"]
        assert report["ok"] == row["ok"] == (not gap)
        assert bool(report["sendBacks"]) == bool(gap)


def test_free_spin_contract_roundtrips_and_rotated_bounds_use_world_extents():
    joint = component_contracts._normalize_joint({"type": "spin", "axis": "Y", "parent": "base"})
    assert "range" not in joint
    assert component_parallel_assembly.joints.declare({"cap": joint}, {"cap", "base"})
    _, size, _, _ = component_contracts.placement_box(
        {"sizeYUp": [2., 3., 5.], "centerYUp": [0., 0., 0.], "rotationYDeg": 90.})
    assert list(size.round(6)) == [5., 3., 2.]


def test_separation_of_oblique_plates_with_overlapping_bounds():
    # Two parallel skewed plates have overlapping AABBs on all three axes.
    plate = np.array([[x, x + d, z] for x in (0.0, 1.0) for d in (0.0, 0.1) for z in (0.0, 1.0)])
    for a, b in ((plate, plate + [0, 0.5, 0]), (plate + [0, 0.5, 0], plate)):
        assert _separation(a, b) == pytest.approx(0.4 / np.sqrt(2), abs=1e-5)
    for overlap in (0, 0.04, 0.1):
        assert _separation(plate, plate + [0, overlap, 0]) == 0


def test_a_joint_that_cannot_be_checked_fails_but_a_missing_module_stops_the_check(tmp_path, monkeypatch):
    box = make_box_glb(tmp_path / "box.glb", size=(1., 1., 1.))
    base = {"id": "base", "centerYUp": [0., 0., 0.], "sizeYUp": [1., 1., 1.]}
    cap = {"id": "cap", "centerYUp": [0., 1., 0.], "sizeYUp": [1., 1., 1.]}
    glb = tmp_path / "model.glb"
    component_assembly.assemble_components([{**p, "path": str(box)} for p in [base, cap]], glb)
    joint = {"type": "spin", "axis": "Y", "parent": "base"}
    manifest = {"components": [{"id": "base", "placements": [base]}, {"id": "cap", "placements": [cap], "interfaces": [
        {"neighbourId": "base", "source": "declared", "joint": joint}]}]}

    def inspect(error):
        def check(*_args, **_options):
            raise error
        monkeypatch.setattr(component_parallel_assembly.joints, "check", check)
        return component_parallel_assembly.check_assembly_interfaces(glb, manifest, {"cap": "cap", "base": "base"})

    report = inspect(ValueError("open solid"))
    assert not report["ok"] and report["joints"]["warnings"] == ["open solid"]
    with pytest.raises(ModuleNotFoundError, match="solver.core"):
        inspect(ModuleNotFoundError("No module named 'solver.core'"))


def _check(tmp_path: Path, specs: list[dict]) -> dict:
    """Assemble one box per spec exactly as planned and check the declared and derived interfaces."""
    box = make_box_glb(tmp_path / "box.glb")
    manifest = make_manifest("am_iface_check", tmp_path, specs)
    glb = tmp_path / "assembly.glb"
    component_assembly.assemble_components(
        [{"path": str(box), **{key: spec[key] for key in ("id", "centerYUp", "sizeYUp")}} for spec in specs], glb
    )
    return component_parallel_assembly.check_assembly_interfaces(glb, manifest, {spec["id"]: spec["id"] for spec in specs})


def _flange(neighbour: str, point: list[float], size: float, **extra) -> dict:
    return {
        "neighbourId": neighbour, "attachPointYUp": point, "attachNormalYUp": [0.0, -1.0, 0.0],
        "matingShape": "flange", "matingSizeM": [size, size], **extra,
    }


def test_deterministic_interface_checks_detect_gap_and_penetration(tmp_path: Path) -> None:
    base = {"id": "base", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]}
    cap = {"id": "cap", "sizeYUp": [0.5, 0.5, 0.5]}

    # The base ends at 0.50 and the cap starts at 0.58: 0.08 m apart, tolerance 0.005 m.
    declared = [_flange("base", [0.0, 0.5, 0.0], 0.5, clearanceToleranceM=0.005)]
    gap = _check(tmp_path, [base, {**cap, "centerYUp": [0.0, 0.83, 0.0], "interfaces": declared}])
    assert gap["ok"] is False and gap["sendBacks"]
    assert any(c["gapM"] is not None and c["gapM"] > 0.05 for c in gap["interfaceChecks"])

    # Sunk deep into the base, with no declared interface.
    sunk = _check(tmp_path, [base, {**cap, "centerYUp": [0.0, 0.35, 0.0]}])
    assert sunk["ok"] is False
    assert any(c["clearanceState"] in ("penetrating", "contained") for c in sunk["interfaceChecks"])


def test_joint_limit_check_flags_a_hatch_that_swings_into_a_wall(tmp_path: Path) -> None:
    hinge = {"type": "hinge", "parent": "hull", "axis": "X", "range": [-120, 10], "origin": [0.0, 0.5, -0.1]}
    report = _check(tmp_path, [
        {"id": "hull", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
        {"id": "back_wall", "centerYUp": [0.0, 0.75, -0.35], "sizeYUp": [1.0, 0.5, 0.2]},
        {
            "id": "hatch", "centerYUp": [0.0, 0.55, 0.1], "sizeYUp": [0.4, 0.1, 0.4],
            "interfaces": [_flange("hull", [0.0, 0.5, 0.1], 0.4, clearanceToleranceM=0.01, joint=hinge)],
        },
    ])
    (check,) = [c["jointCheck"] for c in report["interfaceChecks"] if c.get("jointCheck")]
    assert check["node"] == "hatch" and check["verified"] is True
    assert check["hits"], "the hatch reaches the back wall within its range"
    assert report["ok"] is False
    assert any(sb["componentId"] == "hatch" for sb in report["sendBacks"])


def test_a_joint_check_that_broke_says_nothing_about_the_joints(tmp_path: Path, monkeypatch) -> None:
    hinge = {"type": "hinge", "parent": "hull", "axis": "X", "range": [-10, 10], "origin": [0.0, 0.5, 0.0]}
    specs = [
        {"id": "hull", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
        {"id": "hatch", "centerYUp": [0.0, 0.55, 0.0], "sizeYUp": [0.4, 0.1, 0.4],
         "interfaces": [_flange("hull", [0.0, 0.5, 0.0], 0.4, joint=hinge)]},
    ]

    def ends_with(problem: Exception) -> dict:
        def check(*_given, **_options):
            raise problem

        monkeypatch.setattr(component_parallel_assembly.joints, "check", check)
        return _check(tmp_path, specs)

    with pytest.raises(OSError):
        ends_with(OSError("the disk is gone"))
    assert ends_with(Problem(422, "the axis lies outside of the part"))["ok"] is False


def test_assembly_run_is_isolated_and_sends_back_only_the_mismatched_component(tmp_path: Path) -> None:
    mismatch = "Measured gap 0.038m at turret flange (max 0.006m)"
    job = ParallelJob(
        tmp_path,
        [
            {"id": "base", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {
                "id": "turret", "centerYUp": [-0.35, 0.75, 0.0], "sizeYUp": [0.3, 0.5, 0.3],
                "placements": [
                    {"id": "turret_l", "centerYUp": [-0.35, 0.75, 0.0], "rotationYDeg": 0},
                    {"id": "turret_r", "centerYUp": [0.35, 0.75, 0.0], "rotationYDeg": 180},
                ],
            },
        ],
        send_back_once_id="turret", send_back_mismatch=mismatch,
    )
    final = job.run_pipeline(concept_image_path=make_dummy_sheet(job.dir / "reference.png"))

    assert final["stage"] == "completed", final.get("error")
    assembly = final["assembly"]
    assert assembly["state"] == "done"
    assert [sb["componentId"] for sb in assembly["sendBacks"]] == ["turret"]
    # The delivery has the same shape as in serial mode.
    assert job.store.asset_path(assembly["assetId"]).is_file()
    assert Path(assembly["delivery"]["path"]).is_file()
    assert len(json.loads(Path(assembly["reportPath"]).read_text(encoding="utf-8"))["lods"]) == 3

    # One run per component however many copies are placed; only the turret is reworked, with the measured mismatch.
    starts = job.events("component_start")
    assert sorted(e["component_id"] for e in starts) == ["base", "turret", "turret"]
    first, again = [e for e in starts if e["component_id"] == "turret"]
    assert mismatch in again["instruction"]
    # It sees itself and the assembly it did not fit into; whoever builds a part for the first time gets neither.
    shown = {"assembly_1.png", "assembly_2.png", "last_version_front.png", "last_version_behind.png"}
    assert shown <= set(again["files"]) and not shown & set(first["files"])
    assert "`assembly_1.png`, `assembly_2.png`" in again["instruction"] and "the whole assembly with the version that was sent back" in again["instruction"]
    assert final["components"]["turret"]["assemblyViews"] is None

    runs = job.events("assembly")
    assert len(runs) == 2
    component_dirs = {Path(e["cwd"]).resolve() for e in starts}
    for run in runs:
        # Its own scratch dir, named in its own MCP address and deleted before the job completes.
        cwd = Path(run["cwd"]).resolve()
        assert cwd.is_relative_to(agent_files.scratch_root(job.store).resolve()) and cwd not in component_dirs
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(run["mcp_url"]).query)
        assert qs["run"] == ["app"] and qs["workdir"] == [str(cwd)]
        assert not cwd.exists()
        # Everything finished so far is handed over.
        assert run["components"] == ["base.glb", "turret.glb"] and run["contract_ids"] == ["base", "turret"]
        assert run["has_concept"] and run["has_candidate_glb"] and run["interface_ok"] is True
    assert not any(path.exists() for path in component_dirs)
