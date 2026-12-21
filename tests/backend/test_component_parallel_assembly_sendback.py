"""Tests for assembly interface checks (gaps, intersections, joint limits) and targeted send-back."""
from __future__ import annotations

import sys
from pathlib import Path

from core_daemon import component_assembly, component_contracts, component_parallel_assembly
from core_daemon.store import Store

from _component_parallel_helpers import (
    make_box_glb,
    make_dummy_sheet,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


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


def test_deterministic_interface_checks_detect_gap_and_penetration(tmp_path: Path) -> None:
    box_glb = make_box_glb(tmp_path / "box.glb", size=(1.0, 1.0, 1.0))

    # Case 1: Declared interface with a 0.08m gap (exceeds 0.005m tolerance)
    manifest_gap = make_manifest(
        "am_iface_gap",
        tmp_path,
        [
            {"id": "base", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {
                "id": "cap",
                "centerYUp": [0.0, 0.83, 0.0],  # base top=0.50, cap bottom=0.58 -> 0.08m gap
                "sizeYUp": [0.5, 0.5, 0.5],
                "interfaces": [
                    {
                        "neighbour_id": "base",
                        "attach_point_y_up": [0.0, 0.5, 0.0],
                        "attach_normal_y_up": [0.0, -1.0, 0.0],
                        "mating_shape": "flange",
                        "mating_size_m": [0.5, 0.5],
                        "clearance_tolerance_m": 0.005,
                    }
                ],
            },
        ],
    )
    gap_glb = tmp_path / "gap_asm.glb"
    component_assembly.assemble_components(
        [
            {"id": "base", "path": str(box_glb), "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {"id": "cap", "path": str(box_glb), "centerYUp": [0.0, 0.83, 0.0], "sizeYUp": [0.5, 0.5, 0.5]},
        ],
        gap_glb,
    )
    report_gap = component_parallel_assembly.check_assembly_interfaces(
        gap_glb,
        manifest_gap,
        {"base": "base", "cap": "cap"},
    )
    assert report_gap["ok"] is False
    assert report_gap["sendBacks"]
    assert any(c["gapM"] is not None and c["gapM"] > 0.05 for c in report_gap["interfaceChecks"])

    # Case 2: Severe penetration (>15% smaller volume)
    manifest_pen = make_manifest(
        "am_iface_pen",
        tmp_path,
        [
            {"id": "base", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {
                "id": "cap",
                "centerYUp": [0.0, 0.35, 0.0],  # deeply sunk inside base
                "sizeYUp": [0.5, 0.5, 0.5],
            },
        ],
    )
    pen_glb = tmp_path / "pen_asm.glb"
    component_assembly.assemble_components(
        [
            {"id": "base", "path": str(box_glb), "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {"id": "cap", "path": str(box_glb), "centerYUp": [0.0, 0.35, 0.0], "sizeYUp": [0.5, 0.5, 0.5]},
        ],
        pen_glb,
    )
    report_pen = component_parallel_assembly.check_assembly_interfaces(
        pen_glb,
        manifest_pen,
        {"base": "base", "cap": "cap"},
    )
    assert report_pen["ok"] is False
    assert any(c["clearanceState"] in ("penetrating", "contained") for c in report_pen["interfaceChecks"])


def test_deterministic_joint_limit_check_passes_clear_hinge_and_flags_collision(tmp_path: Path) -> None:
    box_glb = make_box_glb(tmp_path / "box.glb", size=(1.0, 1.0, 1.0))

    # Hinge hatch mounted at top-back edge of hull; swinging backward into a tall wall collides
    manifest = make_manifest(
        "am_iface_joint",
        tmp_path,
        [
            {"id": "hull", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {"id": "back_wall", "centerYUp": [0.0, 0.75, -0.35], "sizeYUp": [1.0, 0.5, 0.2]},
            {
                "id": "hatch",
                "centerYUp": [0.0, 0.55, 0.1],
                "sizeYUp": [0.4, 0.1, 0.4],
                "interfaces": [
                    {
                        "neighbour_id": "hull",
                        "attach_point_y_up": [0.0, 0.5, 0.1],
                        "attach_normal_y_up": [0.0, -1.0, 0.0],
                        "mating_shape": "flange",
                        "mating_size_m": [0.4, 0.4],
                        "clearance_tolerance_m": 0.01,
                        "joint": {
                            "type": "hinge",
                            "parent": "hull",
                            "axis": "X",
                            "range": [-120, 10],
                            "origin": [0.0, 0.5, -0.1],
                        },
                    }
                ],
            },
        ],
    )
    asm_glb = tmp_path / "joint_asm.glb"
    component_assembly.assemble_components(
        [
            {"id": "hull", "path": str(box_glb), "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {"id": "back_wall", "path": str(box_glb), "centerYUp": [0.0, 0.75, -0.35], "sizeYUp": [1.0, 0.5, 0.2]},
            {"id": "hatch", "path": str(box_glb), "centerYUp": [0.0, 0.55, 0.1], "sizeYUp": [0.4, 0.1, 0.4]},
        ],
        asm_glb,
    )
    report = component_parallel_assembly.check_assembly_interfaces(
        asm_glb,
        manifest,
        {"hull": "hull", "back_wall": "back_wall", "hatch": "hatch"},
    )
    joint_checks = [c["jointCheck"] for c in report["interfaceChecks"] if c.get("jointCheck")]
    assert joint_checks and joint_checks[0]["node"] == "hatch"
    assert joint_checks[0]["verified"] is True
    assert joint_checks[0]["hits"], "Expected swinging hatch to hit back_wall within [-120, 10]"
    assert report["ok"] is False
    assert any(sb["componentId"] == "hatch" for sb in report["sendBacks"])


def test_assembly_send_back_reworks_only_mismatched_component_with_measured_mismatch(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_sendback_0001"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    concept = make_dummy_sheet(job_dir / "reference.png")
    trace_file = tmp_path / "trace_sb.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(1.0, 1.0, 1.0))

    fake = write_fake_parallel_cli(
        tmp_path / "fake_sb.py",
        trace_file=trace_file,
        glb_source=box_glb,
        send_back_once_id="turret",
        send_back_mismatch="Measured gap 0.038m at turret flange (max 0.006m)",
    )

    manifest = make_manifest(
        job_id,
        tmp_path,
        [
            {"id": "base", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {
                "id": "turret",
                "centerYUp": [-0.35, 0.75, 0.0],
                "sizeYUp": [0.3, 0.5, 0.3],
                "placements": [
                    {"id": "turret_l", "center_y_up": [-0.35, 0.75, 0.0], "rotation_y_deg": 0},
                    {"id": "turret_r", "center_y_up": [0.35, 0.75, 0.0], "rotation_y_deg": 180},
                ],
            },
        ],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")

    final_state = component_parallel_assembly.execute_component_parallel_pipeline(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        decision=decision,
        cli_name="claude",
        cli_exe=sys.executable,
        concept_image_path=concept,
        concurrency=2,
        component_timeout_s=30.0,
        assembly_timeout_s=30.0,
        run_post_steps=False,
        run_assembly_agent=True,
        build_cmd_fn=patched_builder(fake),
    )

    assert final_state["stage"] == "completed", f"Unexpected error: {final_state.get('error')}"
    assert final_state["assembly"]["state"] == "done"
    assert final_state["assembly"]["assetId"]
    assert len(final_state["assembly"]["sendBacks"]) == 1
    assert final_state["assembly"]["sendBacks"][0]["componentId"] == "turret"

    events = read_trace(trace_file)
    comp_starts = [e for e in events if e["kind"] == "component_start"]
    # `base` ran ONCE; `turret` ran TWICE (initial + targeted send-back), never restarted per copy!
    assert [e["component_id"] for e in comp_starts].count("base") == 1
    assert [e["component_id"] for e in comp_starts].count("turret") == 2
    turret_runs = [e for e in comp_starts if e["component_id"] == "turret"]
    assert "Measured gap 0.038m at turret flange" in turret_runs[1]["instruction"]

    # Assembly ran twice (round 1 send-back, round 2 accept), both scratch dirs cleaned up
    asm_runs = [e for e in events if e["kind"] == "assembly"]
    assert len(asm_runs) == 2
    assert all(not Path(a["cwd"]).exists() for a in asm_runs)
