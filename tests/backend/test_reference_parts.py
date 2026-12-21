"""Tests for M1: reference_parts & reference_outline (synthetic PIL 4-view sheets, no Blender)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.reference_parts import extract_reference_outline, extract_reference_parts
from core_daemon.store import Store


def _render_synthetic_4view(
    shapes: list[dict],
    out_path: Path,
    tile: int = 320,
    px_per_unit: float = 110.0,
) -> Path:
    """Render a 2x2 synthetic 4-view sheet (TL iso, TR top, BL front, BR side) from analytical 3D primitives.

    Each shape is a dict:
      - kind: "box" -> x: (x0, x1), y: (y0, y1), z: (z0, z1), color: (R, G, B)
      - kind: "cyl_z" -> cx, cy, r, z: (z0, z1), color: (R, G, B)
    World coords: X=width (centered ~0), Y=length (centered ~0), Z=height (bottom at 0).
    Camera conventions (exact match to fidelity.AXES_LEGEND):
      top:   u = +Y, v = +X
      side:  u = +Y, v = -Z
      front: u = +X, v = -Z
    """
    bg = (248, 249, 252)
    sheet = Image.new("RGB", (tile * 2, tile * 2), bg)

    # Compute overall bounds so the silhouette is centered cleanly inside each quadrant
    xs, ys, zs = [], [], []
    for s in shapes:
        if s["kind"] == "box":
            xs.extend(s["x"])
            ys.extend(s["y"])
            zs.extend(s["z"])
        elif s["kind"] == "cyl_z":
            xs.extend([s["cx"] - s["r"], s["cx"] + s["r"]])
            ys.extend([s["cy"] - s["r"], s["cy"] + s["r"]])
            zs.extend(s["z"])
    mx = 0.5 * (min(xs) + max(xs))
    my = 0.5 * (min(ys) + max(ys))
    mz = 0.5 * (min(zs) + max(zs))

    c = tile * 0.5

    def _draw_top() -> Image.Image:
        im = Image.new("RGB", (tile, tile), bg)
        dr = ImageDraw.Draw(im)
        # Painter's order: lower Z first, higher Z on top
        ordered = sorted(shapes, key=lambda s: s["z"][1])
        for s in ordered:
            if s["kind"] == "box":
                u0 = c + (s["y"][0] - my) * px_per_unit
                u1 = c + (s["y"][1] - my) * px_per_unit
                v0 = c + (s["x"][0] - mx) * px_per_unit
                v1 = c + (s["x"][1] - mx) * px_per_unit
                dr.rectangle([u0, v0, u1, v1], fill=s["color"])
            elif s["kind"] == "cyl_z":
                u0 = c + (s["cy"] - s["r"] - my) * px_per_unit
                u1 = c + (s["cy"] + s["r"] - my) * px_per_unit
                v0 = c + (s["cx"] - s["r"] - mx) * px_per_unit
                v1 = c + (s["cx"] + s["r"] - mx) * px_per_unit
                dr.ellipse([u0, v0, u1, v1], fill=s["color"])
        return im

    def _draw_side() -> Image.Image:
        im = Image.new("RGB", (tile, tile), bg)
        dr = ImageDraw.Draw(im)
        # Camera at +X looking -X: higher X is closer -> draw lower X first
        ordered = sorted(shapes, key=lambda s: s["x"][1] if s["kind"] == "box" else s["cx"] + s["r"])
        for s in ordered:
            if s["kind"] == "box":
                u0 = c + (s["y"][0] - my) * px_per_unit
                u1 = c + (s["y"][1] - my) * px_per_unit
                v0 = c - (s["z"][1] - mz) * px_per_unit
                v1 = c - (s["z"][0] - mz) * px_per_unit
                dr.rectangle([u0, v0, u1, v1], fill=s["color"])
            elif s["kind"] == "cyl_z":
                u0 = c + (s["cy"] - s["r"] - my) * px_per_unit
                u1 = c + (s["cy"] + s["r"] - my) * px_per_unit
                v0 = c - (s["z"][1] - mz) * px_per_unit
                v1 = c - (s["z"][0] - mz) * px_per_unit
                dr.rectangle([u0, v0, u1, v1], fill=s["color"])
        return im

    def _draw_front() -> Image.Image:
        im = Image.new("RGB", (tile, tile), bg)
        dr = ImageDraw.Draw(im)
        # Camera at -Y looking +Y: lower Y is closer -> draw higher Y first
        ordered = sorted(shapes, key=lambda s: -(s["y"][0] if s["kind"] == "box" else s["cy"] - s["r"]))
        for s in ordered:
            if s["kind"] == "box":
                u0 = c + (s["x"][0] - mx) * px_per_unit
                u1 = c + (s["x"][1] - mx) * px_per_unit
                v0 = c - (s["z"][1] - mz) * px_per_unit
                v1 = c - (s["z"][0] - mz) * px_per_unit
                dr.rectangle([u0, v0, u1, v1], fill=s["color"])
            elif s["kind"] == "cyl_z":
                u0 = c + (s["cx"] - s["r"] - mx) * px_per_unit
                u1 = c + (s["cx"] + s["r"] - mx) * px_per_unit
                v0 = c - (s["z"][1] - mz) * px_per_unit
                v1 = c - (s["z"][0] - mz) * px_per_unit
                dr.rectangle([u0, v0, u1, v1], fill=s["color"])
        return im

    # TL: simple iso placeholder (non-empty silhouette)
    iso = _draw_front()
    sheet.paste(iso, (0, 0))
    sheet.paste(_draw_top(), (tile, 0))
    sheet.paste(_draw_front(), (0, tile))
    sheet.paste(_draw_side(), (tile, tile))
    sheet.save(out_path)
    return out_path


def test_box_and_cylinder_two_colors(tmp_path: Path) -> None:
    """Box + cylinder in two distinct colors -> 2 parts, bbox error < 2% of longest side, visibleIn all 3 views."""
    # Overall bounds: X in [-0.5, 0.5] (W=1.0), Y in [-1.0, 1.0] (L=2.0), Z in [0.0, 1.2] (H=1.2)
    # Longest side = 2.0 (working units)
    shapes = [
        {"kind": "box", "x": (-0.5, 0.5), "y": (-1.0, 0.2), "z": (0.0, 0.8), "color": (210, 65, 55)},
        {"kind": "cyl_z", "cx": 0.0, "cy": 0.6, "r": 0.4, "z": (0.0, 1.2), "color": (55, 130, 215)},
    ]
    sheet = _render_synthetic_4view(shapes, tmp_path / "box_cyl.png")
    res = extract_reference_parts(sheet)

    assert res["units"] == "working"
    assert res["scale"]["longest"] == pytest.approx(2.0, abs=1e-3)
    assert len(res["parts"]) == 2

    tol = 0.02 * res["scale"]["longest"]  # < 2% of longest side = 0.04

    # Identify box (red) and cylinder (blue) by color
    red_parts = [p for p in res["parts"] if int(p["color"][1:3], 16) > 150]
    blue_parts = [p for p in res["parts"] if int(p["color"][5:7], 16) > 150]
    assert len(red_parts) == 1
    assert len(blue_parts) == 1

    box = red_parts[0]
    cyl = blue_parts[0]
    assert box["visibleIn"] == ["top", "side", "front"]
    assert cyl["visibleIn"] == ["top", "side", "front"]

    # Check box bbox: X [-0.5, 0.5], Y [-1.0, 0.2], Z [0.0, 0.8]
    assert box["bbox"]["x"][0] == pytest.approx(-0.5, abs=tol)
    assert box["bbox"]["x"][1] == pytest.approx(0.5, abs=tol)
    assert box["bbox"]["y"][0] == pytest.approx(-1.0, abs=tol)
    assert box["bbox"]["y"][1] == pytest.approx(0.2, abs=tol)
    assert box["bbox"]["z"][0] == pytest.approx(0.0, abs=tol)
    assert box["bbox"]["z"][1] == pytest.approx(0.8, abs=tol)

    # Check cylinder bbox: X [-0.4, 0.4], Y [0.2, 1.0], Z [0.0, 1.2]
    assert cyl["bbox"]["x"][0] == pytest.approx(-0.4, abs=tol)
    assert cyl["bbox"]["x"][1] == pytest.approx(0.4, abs=tol)
    assert cyl["bbox"]["y"][0] == pytest.approx(0.2, abs=tol)
    assert cyl["bbox"]["y"][1] == pytest.approx(1.0, abs=tol)
    assert cyl["bbox"]["z"][0] == pytest.approx(0.0, abs=tol)
    assert cyl["bbox"]["z"][1] == pytest.approx(1.2, abs=tol)

    # Outlines present for all three views
    for p in (box, cyl):
        for v in ("top", "side", "front"):
            assert len(p["outlines"][v]) >= 4


def test_symmetric_pair_of_blocks(tmp_path: Path) -> None:
    """Two left-right symmetric blocks about X=0 must be flagged symmetricX=True."""
    shapes = [
        {"kind": "box", "x": (-0.8, -0.3), "y": (-0.4, 0.4), "z": (0.0, 0.6), "color": (70, 180, 95)},
        {"kind": "box", "x": (0.3, 0.8), "y": (-0.4, 0.4), "z": (0.0, 0.6), "color": (70, 180, 95)},
    ]
    sheet = _render_synthetic_4view(shapes, tmp_path / "sym_blocks.png")
    res = extract_reference_parts(sheet)

    assert len(res["parts"]) == 2
    assert all(p["symmetricX"] is True for p in res["parts"])


def test_asymmetric_block_not_symmetric(tmp_path: Path) -> None:
    """An off-center block with no mirror counterpart should have symmetricX=False."""
    shapes = [
        {"kind": "box", "x": (-0.5, 0.5), "y": (-0.6, 0.6), "z": (0.0, 0.6), "color": (160, 160, 165)},
        {"kind": "box", "x": (0.5, 0.9), "y": (-0.2, 0.2), "z": (0.1, 0.5), "color": (220, 140, 40)},
    ]
    sheet = _render_synthetic_4view(shapes, tmp_path / "asym_blocks.png")
    res = extract_reference_parts(sheet)

    orange = [p for p in res["parts"] if int(p["color"][1:3], 16) > 190]
    assert len(orange) == 1
    assert orange[0]["symmetricX"] is False


def test_monochrome_object_and_reference_outline(tmp_path: Path) -> None:
    """Single-color L-shaped composition -> 1 part; reference_outline crops a sub-region accurately."""
    shapes = [
        {"kind": "box", "x": (-0.5, 0.5), "y": (-1.0, 0.4), "z": (0.0, 0.5), "color": (110, 130, 150)},
        {"kind": "box", "x": (-0.5, 0.5), "y": (0.0, 1.0), "z": (0.0, 1.0), "color": (110, 130, 150)},
    ]
    sheet = _render_synthetic_4view(shapes, tmp_path / "mono.png")
    res = extract_reference_parts(sheet)

    assert len(res["parts"]) == 1
    assert res["parts"][0]["visibleIn"] == ["top", "side", "front"]

    # Crop the taller right half in side view: y in [0.0, 1.0], z in [0.5, 1.0]
    crop = extract_reference_outline(sheet, "side", {"y": [0.0, 1.0], "z": [0.5, 1.0]})
    assert crop["view"] == "side"
    assert crop["units"] == "working"
    assert len(crop["outline"]) >= 4
    ys = [pt[0] for pt in crop["outline"]]
    zs = [pt[1] for pt in crop["outline"]]
    assert min(ys) == pytest.approx(0.0, abs=0.05)
    assert max(ys) == pytest.approx(1.0, abs=0.05)
    assert min(zs) == pytest.approx(0.5, abs=0.05)
    assert max(zs) == pytest.approx(1.0, abs=0.05)


def test_target_length_sets_meter_units(tmp_path: Path) -> None:
    """Passing target_length switches units to meters and scales longest dimension to target_length."""
    shapes = [
        {"kind": "box", "x": (-0.4, 0.4), "y": (-1.0, 1.0), "z": (0.0, 0.6), "color": (200, 90, 70)},
    ]
    sheet = _render_synthetic_4view(shapes, tmp_path / "meters.png")
    res = extract_reference_parts(sheet, target_length=0.75)

    assert res["units"] == "m"
    assert res["scale"]["longest"] == pytest.approx(0.75, abs=1e-3)
    assert max(res["scale"]["dimensions"]) == pytest.approx(0.75, abs=0.01)
    # Width/Length ratio = 0.8 / 2.0 = 0.4 -> W = 0.30 m
    assert res["scale"]["dimensions"][0] == pytest.approx(0.30, abs=0.015)
    assert res["scale"]["dimensions"][1] == pytest.approx(0.75, abs=0.015)


def test_mcp_reference_parts_and_outline_actions(tmp_path: Path) -> None:
    """MCP model_3d actions reference_parts and reference_outline are wired and callable."""
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    shapes = [
        {"kind": "box", "x": (-0.5, 0.5), "y": (-1.0, 0.2), "z": (0.0, 0.8), "color": (210, 65, 55)},
        {"kind": "cyl_z", "cx": 0.0, "cy": 0.6, "r": 0.4, "z": (0.0, 1.2), "color": (55, 130, 215)},
    ]
    sheet = _render_synthetic_4view(shapes, tmp_path / "mcp_sheet.png")

    async def _run():
        tool = mcp._tool_manager.get_tool("model_3d")
        assert tool is not None
        assert "reference_parts" in (tool.description or "")
        assert "reference_outline" in (tool.description or "")
        r1 = await tool.fn(action="reference_parts", params={"ref_image_path": str(sheet), "target_length": 1.5})
        r2 = await tool.fn(
            action="reference_outline",
            params={"ref_image_path": str(sheet), "view": "top", "bbox": [-0.5, -1.0, 0.5, 0.2], "target_length": 1.5},
        )
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1["ok"] is True
    assert r1["data"]["units"] == "m"
    assert len(r1["data"]["parts"]) == 2
    assert r2["ok"] is True
    assert len(r2["data"]["outline"]) >= 4
