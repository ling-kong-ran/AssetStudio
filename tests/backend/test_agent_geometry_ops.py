"""Tests for M2: general Blender geometry ops in blender_session."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core_daemon.fidelity import _iou, load_view
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from core_daemon.voxel_carving import carve_multiview_voxel_mesh
from blender_env import has_blender

_HAS_BLENDER = has_blender()
pytestmark = pytest.mark.skipif(not _HAS_BLENDER, reason="Blender executable not available")


def _call_session(mcp, params: dict) -> dict:
    async def _run():
        tool = mcp._tool_manager.get_tool("model_3d")
        assert tool is not None
        return await tool.fn(action="blender_session", params=params)

    return asyncio.run(_run())


def _rasterize_outline(view: str, poly: list[list[float]], size: int = 256) -> np.ndarray:
    """Rasterize a 2D world outline in the view's image orientation (top: u=+Y,v=+X; side: u=+Y,v=-Z; front: u=+X,v=-Z)."""
    pts = np.asarray(poly, dtype=np.float64)
    if view == "top":
        us, vs = pts[:, 1], pts[:, 0]
    elif view == "side":
        us, vs = pts[:, 0], -pts[:, 1]
    else:  # front
        us, vs = pts[:, 0], -pts[:, 1]
    u0, u1 = float(us.min()), float(us.max())
    v0, v1 = float(vs.min()), float(vs.max())
    span = max(u1 - u0, v1 - v0, 1e-6)
    sc = (size - 32.0) / span
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    c = size * 0.5
    px_pts = [(c + (u - cu) * sc, c + (v - cv) * sc) for u, v in zip(us, vs)]
    im = Image.new("L", (size, size), 0)
    ImageDraw.Draw(im).polygon(px_pts, fill=255)
    return np.asarray(im) > 127


def _fit_mask_square(mask: np.ndarray, size: int = 256) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return np.zeros((size, size), dtype=bool)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    sw, sh = x1 - x0, y1 - y0
    sc = (size - 32.0) / max(sw, sh)
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    sub = Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)
    out = np.zeros((size, size), dtype=bool)
    out[oy : oy + nh, ox : ox + nw] = np.asarray(sub) >= 128
    return out


def test_extrude_outline_square_and_replace_guard(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    sid = "m2_extrude"

    outline = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
    res = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "extrude_outline",
            "part_id": "block_a",
            "view": "top",
            "outline": outline,
            "depth": [0.0, 0.8],
        },
    )
    assert res["ok"] is True
    part = res["data"]["part"]
    assert part["partId"] == "block_a"
    assert part["isClosed"] is True
    assert part["nonManifoldEdges"] == 0
    assert part["quadRatio"] >= 0.99
    # Bbox accuracy < 0.5%
    assert part["bounds"]["size"][0] == pytest.approx(1.0, rel=0.005)
    assert part["bounds"]["size"][1] == pytest.approx(1.0, rel=0.005)
    assert part["bounds"]["size"][2] == pytest.approx(0.8, rel=0.005)
    assert part["bounds"]["z"][0] == pytest.approx(0.0, abs=0.004)
    assert part["bounds"]["z"][1] == pytest.approx(0.8, abs=0.004)

    # Duplicate part_id without replace=True must fail
    dup = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "extrude_outline",
            "part_id": "block_a",
            "view": "top",
            "outline": outline,
            "depth": [0.0, 1.2],
        },
    )
    assert dup["ok"] is False

    # With replace=True succeeds and updates height to 1.2
    rep = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "extrude_outline",
            "part_id": "block_a",
            "view": "top",
            "outline": outline,
            "depth": [0.0, 1.2],
            "replace": True,
        },
    )
    assert rep["ok"] is True
    assert rep["data"]["part"]["bounds"]["size"][2] == pytest.approx(1.2, rel=0.005)


def test_revolve_outline_cylinder_all_quads(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    sid = "m2_revolve"

    radius = 0.35
    height = 1.1
    res = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "revolve_outline",
            "part_id": "cyl_a",
            "axis": "z",
            "center": [0.1, -0.2],
            "profile": [[0.0, 0.0], [radius, 0.0], [radius, height], [0.0, height]],
            "segments": 32,
        },
    )
    assert res["ok"] is True
    part = res["data"]["part"]
    assert part["partId"] == "cyl_a"
    assert part["isClosed"] is True
    assert part["nonManifoldEdges"] == 0
    assert part["quadRatio"] == 1.0
    # Diameter = 2*radius = 0.70, Height = 1.10 (error < 1%)
    assert part["bounds"]["size"][0] == pytest.approx(2.0 * radius, rel=0.01)
    assert part["bounds"]["size"][1] == pytest.approx(2.0 * radius, rel=0.01)
    assert part["bounds"]["size"][2] == pytest.approx(height, rel=0.01)


def test_loft_sections_three_different_profiles(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    sid = "m2_loft"

    # 3 sections with different point counts: 4-pt square -> 6-pt hexagon -> 8-pt octagon
    sq = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
    hex_ring = [[0.45 * math.cos(2 * math.pi * i / 6), 0.45 * math.sin(2 * math.pi * i / 6)] for i in range(6)]
    oct_ring = [[0.25 * math.cos(2 * math.pi * i / 8), 0.25 * math.sin(2 * math.pi * i / 8)] for i in range(8)]

    res = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "loft_sections",
            "part_id": "loft_a",
            "axis": "z",
            "sections": [
                {"t": 0.0, "outline": sq},
                {"t": 0.6, "outline": hex_ring},
                {"t": 1.2, "outline": oct_ring},
            ],
            "closed_ends": True,
        },
    )
    assert res["ok"] is True
    part = res["data"]["part"]
    assert part["isClosed"] is True
    assert part["nonManifoldEdges"] == 0
    assert part["quadRatio"] == 1.0
    assert part["bounds"]["z"][0] == pytest.approx(0.0, abs=0.005)
    assert part["bounds"]["z"][1] == pytest.approx(1.2, abs=0.005)


def test_intersect_outlines_boolean_and_voxel_l_shape(tmp_path: Path) -> None:
    """L-shape (side) + square (top) + square (front): boolean IoU >= 0.98, voxel IoU >= 0.95."""
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)

    outlines = {
        "top": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        "side": [[-0.5, 0.0], [0.5, 0.0], [0.5, 0.4], [0.0, 0.4], [0.0, 1.0], [-0.5, 1.0]],
        "front": [[-0.5, 0.0], [0.5, 0.0], [0.5, 1.0], [-0.5, 1.0]],
    }
    shots = [
        {"name": "top", "preset": "top", "width": 384, "height": 384, "samples": 4},
        {"name": "side", "preset": "side", "width": 384, "height": 384, "samples": 4},
        {"name": "front", "preset": "front", "width": 384, "height": 384, "samples": 4},
    ]

    # 1. Boolean mode
    res_b = _call_session(
        mcp,
        {
            "session_id": "m2_intersect_bool",
            "op": "intersect_outlines",
            "part_id": "l_bool",
            "outlines": outlines,
            "mode": "boolean",
            "shots": shots,
            "samples": 4,
        },
    )
    assert res_b["ok"] is True
    part_b = res_b["data"]["part"]
    assert part_b["isClosed"] is True
    assert part_b["nonManifoldEdges"] == 0
    caps_b = res_b["data"]["captures"]
    for v in ("top", "side", "front"):
        _, ren_m = load_view(caps_b[v], is_ref=False)
        iou = _iou(_rasterize_outline(v, outlines[v], 256), _fit_mask_square(ren_m, 256))
        assert iou >= 0.98, f"boolean {v} IoU={iou:.4f} < 0.98"

    # 2. Voxel mode
    res_v = _call_session(
        mcp,
        {
            "session_id": "m2_intersect_vox",
            "op": "intersect_outlines",
            "part_id": "l_vox",
            "outlines": outlines,
            "mode": "voxel",
            "resolution": 64,
            "smooth": 0.0,
            "shots": shots,
            "samples": 4,
        },
    )
    assert res_v["ok"] is True
    part_v = res_v["data"]["part"]
    assert part_v["isClosed"] is True
    assert part_v["nonManifoldEdges"] == 0
    assert part_v["quadRatio"] == 1.0
    caps_v = res_v["data"]["captures"]
    for v in ("top", "side", "front"):
        _, ren_m = load_view(caps_v[v], is_ref=False)
        iou = _iou(_rasterize_outline(v, outlines[v], 256), _fit_mask_square(ren_m, 256))
        assert iou >= 0.95, f"voxel {v} IoU={iou:.4f} < 0.95"


def test_hull_section_and_envelope_check(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    sid = "m2_env"

    # Create hull cube: [-0.5, 0.5] x [-0.5, 0.5] x [0.0, 1.0] (volume = 1.0)
    r_hull = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "extrude_outline",
            "part_id": "Carved_BaseMesh",
            "view": "top",
            "outline": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
            "depth": [0.0, 1.0],
        },
    )
    assert r_hull["ok"] is True

    # hull_section requires explicit object name (no implicit Carved_BaseMesh fallback)
    r_sec_missing = _call_session(mcp, {"session_id": sid, "op": "hull_section", "axis": "z", "at": 0.5})
    assert r_sec_missing["ok"] is False

    # hull_section at z = 0.5 with explicit object should return 1 square loop
    r_sec = _call_session(mcp, {"session_id": sid, "op": "hull_section", "axis": "z", "at": 0.5, "object": "Carved_BaseMesh"})
    assert r_sec["ok"] is True
    sec = r_sec["data"]["hullSection"]
    assert sec["loopCount"] >= 1
    assert len(sec["loops"][0]) >= 4

    # Add a protruding block: x in [0.0, 1.0] (half inside hull, half outside hull!), y in [-0.5, 0.5], z in [0.0, 1.0]
    r_part = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "extrude_outline",
            "part_id": "protruding_block",
            "view": "top",
            "outline": [[0.0, -0.5], [1.0, -0.5], [1.0, 0.5], [0.0, 0.5]],
            "depth": [0.0, 1.0],
        },
    )
    assert r_part["ok"] is True

    r_env = _call_session(
        mcp,
        {
            "session_id": sid,
            "op": "envelope_check",
            "hull_object": "Carved_BaseMesh",
            "parts": ["protruding_block"],
            "resolution": 40,
        },
    )
    assert r_env["ok"] is True
    env = r_env["data"]["envelopeCheck"]
    assert len(env["parts"]) == 1
    p_rep = env["parts"][0]
    assert p_rep["partId"] == "protruding_block"
    # Half of the protruding block sticks outside the hull -> excessRatio ≈ 0.50
    assert p_rep["excessRatio"] == pytest.approx(0.5, abs=0.08)
    # Half of the hull is uncovered -> uncoveredRatio ≈ 0.50
    assert env["uncoveredRatio"] == pytest.approx(0.5, abs=0.08)
    assert env["maxExcessBbox"] is not None
    assert env["maxUncoveredBbox"] is not None


def test_voxel_carve_zero_smooth_preserves_sharp_corners() -> None:
    """Confirm carve_multiview_voxel_mesh with sdf_smooth_sigma=0 preserves crisp hard-surface corners."""
    sq = np.zeros((160, 160), dtype=bool)
    sq[30:130, 30:130] = True
    views = {"top": sq, "right": sq, "front": sq}

    sharp = carve_multiview_voxel_mesh(views=views, resolution=48, target_extent=2.0, sdf_smooth_sigma=0.0)
    smooth = carve_multiview_voxel_mesh(views=views, resolution=48, target_extent=2.0, sdf_smooth_sigma=2.0)

    # Measure farthest corner distance from cube center (0, 0, 1.0).
    # For an ideal 2x2x2 cube, corners sit at distance sqrt(3) ≈ 1.732.
    # Smoothing rounds corners inward; sigma=0 keeps corners much closer to sqrt(3).
    c = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    r_sharp = float(np.linalg.norm(sharp["_verts"] - c, axis=1).max())
    r_smooth = float(np.linalg.norm(smooth["_verts"] - c, axis=1).max())
    assert r_sharp > 1.65, f"Expected sharp corners near sqrt(3)=1.732, got {r_sharp:.3f}"
    assert r_sharp > r_smooth + 0.05
