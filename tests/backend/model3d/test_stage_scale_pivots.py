"""Scale, units, axes and pivots."""
from __future__ import annotations

from pathlib import Path

import pytest

from core_daemon.delivery_audit import audit_delivery
from core_daemon.game_asset import _check_geometry
from core_daemon.stage_quality import check_scale_and_pivots
from core_daemon.store import Problem

from stage_quality_helpers import box_part, failed_checks, write_glb_parts

HINGE = [{"name": "Door", "type": "hinge", "axis": [0.0, 1.0, 0.0], "origin": [0.4, 0.5, 0.2]}]


def _pedestal(**node) -> dict:
    return box_part("Pedestal", (0.8, 1.0, 0.4), (0.0, 0.5, 0.0), **node)


def _door(pivot: tuple[float, float, float]) -> dict:
    """The same door in the same place, hung from `pivot`."""
    return box_part("Door", (0.4, 0.8, 0.06), tuple(c - p for c, p in zip((0.2, 0.5, 0.23), pivot)), translation=pivot)


@pytest.mark.parametrize(
    "parts, joints, defects",
    [
        pytest.param([_pedestal(), _door((0.4, 0.5, 0.2))], HINGE, set(), id="one_metre_with_hinged_door"),
        pytest.param([_pedestal(scale=[100.0] * 3)], None, {"unit_scale", "metre_bounds"}, id="centimetres_as_metres"),
        pytest.param([box_part("Pedestal", (0.8, 0.4, 1.0), (0.0, 0.55, 0.0))], None, {"axes_and_grounding"}, id="z_up_and_floating"),
        pytest.param([_pedestal(), _door((-0.5, 0.0, 0.0))], HINGE, {"part_pivots"}, id="door_pivot_off_the_hinge"),
    ],
)
def test_scale_check_reports_the_planted_defect(tmp_path: Path, parts: list[dict], joints, defects: set[str]) -> None:
    report = check_scale_and_pivots(
        write_glb_parts(tmp_path / "prop.glb", parts), joints=joints, expected_longest=1.0, expected_tallest_axis="Y"
    )
    failed = failed_checks(report)
    assert defects <= failed and bool(defects) == bool(failed)
    assert len(report["metrics"]["pivotAxisViolations"]) == ("part_pivots" in defects)


@pytest.mark.parametrize("longest", [0.004, 1.0, 700.0])
def test_an_object_can_have_any_size_that_was_asked_for(tmp_path: Path, longest: float) -> None:
    path = write_glb_parts(tmp_path / "prop.glb", [box_part("Body", (longest, longest / 2, longest / 4), (0.0, longest / 4, 0.0))])
    for asked, right in ((None, True), (longest, True), (longest * 100, False)):
        assert ("metre_bounds" not in failed_checks(check_scale_and_pivots(path, expected_longest=asked))) == right


def test_product_pipeline_enforces_unit_scale(tmp_path: Path) -> None:
    report = audit_delivery(write_glb_parts(tmp_path / "scaled.glb", [_pedestal(scale=[2.0, 2.0, 2.0])]))
    assert report["scalePivots"]["passed"] is False
    assert any("尺度与轴心" in w for w in report["warnings"])
    with pytest.raises(Problem) as error:
        _check_geometry(report, report)
    assert error.value.status == 422
