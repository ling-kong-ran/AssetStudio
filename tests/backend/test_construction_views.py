"""Tests for M3: automatic append-only construction view tracking in Blender sessions."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from core_daemon.fidelity import (
    load_construction_record,
    load_construction_views,
    merge_construction_views,
    record_construction_views,
)
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fidelity import _renders, _shape, _sheet, _views  # noqa: E402


async def _call(server, name: str, args: dict) -> dict:
    res = await server.call_tool(name, args)
    blocks = res[0] if isinstance(res, tuple) else res
    return json.loads(blocks[0].text)


def test_construction_record_is_append_only_and_cannot_be_stripped(tmp_path: Path) -> None:
    sdir = tmp_path / "sess_a"
    assert load_construction_views(sdir) == []

    record_construction_views(sdir, "extrude_outline", ["top"])
    assert load_construction_views(sdir) == ["top"]

    record_construction_views(sdir, "intersect_outlines", ["side", "front"])
    assert load_construction_views(sdir) == ["top", "side", "front"]

    # Caller passing empty list cannot remove recorded views
    assert merge_construction_views(sdir, []) == ["top", "side", "front"]
    assert merge_construction_views(sdir, None) == ["top", "side", "front"]
    # Caller can only add extra views
    assert merge_construction_views(sdir, ["iso"]) == ["top", "side", "front", "iso"]

    rec = load_construction_record(sdir)
    assert len(rec["events"]) == 2
    assert rec["events"][0]["op"] == "extrude_outline"
    assert rec["events"][1]["op"] == "intersect_outlines"


def test_fresh_session_scoring_matches_default_behavior(tmp_path: Path) -> None:
    """A new session with no modeling operations keeps legacy behavior (no views marked construction)."""
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    ref = _sheet(_views(_shape()), tmp_path / "ref.png")
    renders = _renders(_views(_shape(stretch_l=1.06)), tmp_path / "r")

    sc_plain = asyncio.run(
        _call(mcp, "model_3d", {"action": "fidelity_score", "params": {"ref_image_path": str(ref), "render_views": renders}})
    )
    sc_fresh_sess = asyncio.run(
        _call(
            mcp,
            "model_3d",
            {"action": "fidelity_score", "params": {"ref_image_path": str(ref), "render_views": renders, "session_id": "fresh_s"}},
        )
    )
    assert sc_plain["ok"] is True and sc_fresh_sess["ok"] is True
    assert sc_fresh_sess["data"]["constructionViews"] == []
    assert sc_fresh_sess["data"]["heldOutViews"] == []
    assert sc_fresh_sess["data"]["overallScore"] == sc_plain["data"]["overallScore"]
    for v in ("top", "side", "front"):
        assert sc_fresh_sess["data"]["perView"][v]["role"] == "unspecified"


def test_fidelity_score_with_session_id_enforces_recorded_construction_views(tmp_path: Path) -> None:
    """Recorded ortho views cannot be removed by passing construction_views=[]."""
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    sid = "tracked_s"
    sdir = store.root / "blender_sessions" / sid
    record_construction_views(sdir, "voxel_carve", ["top", "side", "front"])

    ref = _sheet(_views(_shape()), tmp_path / "ref.png")
    renders = _renders(_views(_shape()), tmp_path / "r")
    # Also supply an iso render (using front image as synthetic fitted iso panel)
    renders["iso"] = renders["front"]

    sc = asyncio.run(
        _call(
            mcp,
            "model_3d",
            {
                "action": "fidelity_score",
                "params": {
                    "ref_image_path": str(ref),
                    "render_views": renders,
                    "session_id": sid,
                    "iso_camera_fitted": True,
                    "construction_views": [],  # attempt to clear must be ignored!
                },
            },
        )
    )
    assert sc["ok"] is True, sc
    data = sc["data"]
    assert data["constructionViews"] == ["top", "side", "front"]
    assert data["heldOutViews"] == ["iso"]
    for v in ("top", "side", "front"):
        assert data["perView"][v]["role"] == "construction"
    assert data["perView"]["iso"]["role"] == "held_out"
    # Headline overallScore must equal the held-out iso overall score only
    assert data["overallScore"] == pytest.approx(data["perView"]["iso"]["overall"], abs=0.05)
