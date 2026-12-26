"""Tests for M1: reference_parts & reference_outline (synthetic PIL 4-view sheets, no Blender)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.reference_parts import extract_reference_outline, extract_reference_parts
from core_daemon.store import Store

RED, BLUE, GREEN, GREY, ORANGE = (210, 65, 55), (55, 130, 215), (70, 180, 95), (160, 160, 165), (220, 140, 40)
# (x range, y range, z range, colour, drawn round from above). 2.0 long, 1.0 wide, 1.2 high together.
BOX = ((-0.5, 0.5), (-1.0, 0.2), (0.0, 0.8), RED, False)
CYLINDER = ((-0.4, 0.4), (0.2, 1.0), (0.0, 1.2), BLUE, True)


def _sheet(path: Path, *shapes) -> Path:
    """A 2x2 sheet at 110 px per unit, in the frames of fidelity.AXES_LEGEND: iso slot (drawn as the front) and top,
    then front and side."""
    tile, unit = 320, 110
    middle = [(min(s[axis][0] for s in shapes) + max(s[axis][1] for s in shapes)) / 2 for axis in range(3)]
    sheet = Image.new("RGB", (tile * 2, tile * 2), (248, 249, 252))
    draw = ImageDraw.Draw(sheet)
    front, top, side = (lambda s: -s[1][0]), (lambda s: s[2][1]), (lambda s: s[0][1])  # what is nearer covers the rest
    for left, upper, u, v, down, nearness in ((0, 0, 0, 2, -1, front), (tile, 0, 1, 0, 1, top),
                                              (0, tile, 0, 2, -1, front), (tile, tile, 1, 2, -1, side)):
        for shape in sorted(shapes, key=nearness):
            x0, x1 = (left + tile / 2 + (edge - middle[u]) * unit for edge in shape[u])
            y0, y1 = sorted(upper + tile / 2 + down * (edge - middle[v]) * unit for edge in shape[v])
            (draw.ellipse if shape[4] and nearness is top else draw.rectangle)((x0, y0, x1, y1), fill=shape[3])
    sheet.save(path)
    return path


def _of_colour(result, colour):
    def distance(part):
        return sum(abs(int(part["color"][i : i + 2], 16) - c) for i, c in zip((1, 3, 5), colour))

    return min(result["parts"], key=distance)


def test_box_and_cylinder_two_colors(tmp_path: Path) -> None:
    res = extract_reference_parts(_sheet(tmp_path / "box_cyl.png", BOX, CYLINDER))
    assert res["units"] == "working"
    assert res["scale"]["longest"] == pytest.approx(2.0, abs=1e-3)
    assert len(res["parts"]) == 2
    for shape in (BOX, CYLINDER):
        part = _of_colour(res, shape[3])
        assert part["visibleIn"] == ["top", "side", "front"]
        for axis, extent in zip("xyz", shape):
            assert part["bbox"][axis] == pytest.approx(extent, abs=0.04), axis  # 2% of the longest side
        assert all(len(part["outlines"][view]) >= 4 for view in ("top", "side", "front"))


def test_only_a_part_with_a_mirror_counterpart_is_symmetric(tmp_path: Path) -> None:
    pair = [(x, (-0.4, 0.4), (0.0, 0.6), GREEN, False) for x in ((-0.8, -0.3), (0.3, 0.8))]
    res = extract_reference_parts(_sheet(tmp_path / "pair.png", *pair))
    assert [part["symmetricX"] for part in res["parts"]] == [True, True]

    body = ((-0.5, 0.5), (-0.6, 0.6), (0.0, 0.6), GREY, False)
    lug = ((0.5, 0.9), (-0.2, 0.2), (0.1, 0.5), ORANGE, False)
    res = extract_reference_parts(_sheet(tmp_path / "lug.png", body, lug))
    assert _of_colour(res, ORANGE)["symmetricX"] is False


def test_monochrome_object_and_reference_outline(tmp_path: Path) -> None:
    """Single-color L-shaped composition -> 1 part; reference_outline crops a sub-region accurately."""
    sheet = _sheet(tmp_path / "mono.png", ((-0.5, 0.5), (-1.0, 0.4), (0.0, 0.5), GREY, False),
                   ((-0.5, 0.5), (0.0, 1.0), (0.0, 1.0), GREY, False))
    (part,) = extract_reference_parts(sheet)["parts"]
    assert part["visibleIn"] == ["top", "side", "front"]

    # Crop the taller right half in side view
    crop = extract_reference_outline(sheet, "side", {"y": [0.0, 1.0], "z": [0.5, 1.0]})
    assert crop["view"] == "side" and crop["units"] == "working" and len(crop["outline"]) >= 4
    ys, zs = zip(*crop["outline"])
    assert (min(ys), max(ys)) == pytest.approx((0.0, 1.0), abs=0.05)
    assert (min(zs), max(zs)) == pytest.approx((0.5, 1.0), abs=0.05)


def test_mcp_actions_report_metres_for_a_target_length(tmp_path: Path) -> None:
    mcp = create_compact_mcp(Store(tmp_path / "data"))
    sheet = _sheet(tmp_path / "mcp_sheet.png", BOX, CYLINDER)

    def call(action, **params):
        tool = mcp._tool_manager.get_tool("model_3d")
        res = asyncio.run(tool.fn(action=action, params={"ref_image_path": str(sheet), "target_length": 1.5, **params}))
        assert res["ok"] is True, res
        return res["data"]

    parts = call("reference_parts")
    assert parts["units"] == "m" and len(parts["parts"]) == 2
    assert parts["scale"]["longest"] == pytest.approx(1.5, abs=1e-3)
    # Width, length, height keep the drawn ratios.
    assert parts["scale"]["dimensions"] == pytest.approx([0.75, 1.5, 0.9], abs=0.03)
    outline = call("reference_outline", view="top", bbox=[-0.5, -1.0, 0.5, 0.2])["outline"]
    assert len(outline) >= 4
