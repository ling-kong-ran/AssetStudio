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
from blender_env import has_blender  # noqa: E402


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


@pytest.mark.skipif(not has_blender(), reason="Blender executable not available")
def test_voxel_carve_records_ortho_views_and_audit_scores_only_iso(tmp_path: Path) -> None:
    """End-to-end Blender test: voxel_carve writes construction.json; audit_diff scores only iso even if construction_views=[]."""
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    sid = "m3_voxel_sess"
    ref = _sheet(_views(_shape()), tmp_path / "ref.png")

    r_carve = asyncio.run(
        _call(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "session_id": sid,
                    "op": "voxel_carve",
                    "ref_4view_path": str(ref),
                    "resolution": 36,
                    "sdf_smooth_sigma": 0.0,
                    "run_topo_audit": False,
                },
            },
        )
    )
    assert r_carve["ok"] is True, r_carve
    cjson = store.root / "blender_sessions" / sid / "construction.json"
    assert cjson.is_file()
    rec = json.loads(cjson.read_text(encoding="utf-8"))
    assert rec["views"] == ["top", "right", "front"]
    assert any(ev["op"] == "voxel_carve" for ev in rec["events"])

    # Audit with iso_camera_fitted=True and explicit attempt to pass construction_views=[]
    r_audit = asyncio.run(
        _call(
            mcp,
            "model_3d",
            {
                "action": "blender_session",
                "params": {
                    "session_id": sid,
                    "op": "audit_diff",
                    "ref_4view_path": str(ref),
                    "iso_camera_fitted": True,
                    "construction_views": [],
                    "render_width": 384,
                    "render_height": 384,
                    "samples": 4,
                },
            },
        )
    )
    assert r_audit["ok"] is True, r_audit
    data = r_audit["data"]
    assert data["constructionViews"] == ["top", "side", "front"]
    assert data["heldOutViews"] == ["iso"]
    fid = data["fidelity"]
    assert fid["constructionViews"] == ["top", "side", "front"]
    assert fid["heldOutViews"] == ["iso"]
    for v in ("top", "side", "front"):
        assert fid["perView"][v]["role"] == "construction"
    assert fid["perView"]["iso"]["role"] == "held_out"
    assert fid["overallScore"] == pytest.approx(fid["perView"]["iso"]["overall"], abs=0.05)
