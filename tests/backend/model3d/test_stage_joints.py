"""Joints stage: pivot on its axis, limits, clearance and children that follow."""
from __future__ import annotations

from pathlib import Path

import pytest

from core_daemon.stage_quality import check_joints

from stage_quality_helpers import box_part, failed_checks, write_glb_parts

FIXED_HANDLE = {"Handle": {"type": "fixed", "parent": "Lid"}}


def _lid(low: float, high: float, **extra) -> dict:
    return {"Lid": {"type": "hinge", "axis": "X", "range": [low, high], **extra}}


@pytest.mark.parametrize(
    "joints, defects",
    [
        pytest.param({**_lid(-110, 0), **FIXED_HANDLE}, set(), id="lid_opens_with_its_handle"),
        pytest.param({**_lid(0, 90), **FIXED_HANDLE}, {"limits_respected", "clearance_through_range"}, id="lid_turns_into_body"),
        pytest.param({**_lid(-90, 0, origin=[0.0, 0.72, -0.55]), **FIXED_HANDLE}, {"pivot_on_axis"}, id="origin_off_the_pivot"),
        pytest.param(_lid(-110, 0), {"child_parts_follow"}, id="handle_left_behind"),
    ],
)
def test_joint_check_reports_the_planted_defect(tmp_path: Path, joints: dict, defects: set[str]) -> None:
    # The lid is hinged at its back edge, just above the body, and carries the handle.
    glb = write_glb_parts(tmp_path / "chest.glb", [
        box_part("Body", (0.8, 0.4, 0.5), (0.0, 0.2, 0.0)),
        box_part("Lid", (0.8, 0.08, 0.5), (0.0, 0.04, 0.25), translation=[0.0, 0.42, -0.25]),
        box_part("Handle", (0.24, 0.07, 0.08), (0.0, 0.035, 0.0), translation=[0.0, 0.51, 0.12]),
    ])
    report = check_joints(glb, joints, expected_children={"Lid": ["Handle"]})
    failed = failed_checks(report)
    assert defects <= failed and bool(defects) == bool(failed)
    block = report["metrics"]["rawBlock"]
    assert len(block["pivotErrors"]) == ("pivot_on_axis" in defects)
    if block["pivotErrors"]:
        assert block["ready"] is False
