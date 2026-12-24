"""MCP contract tests for model_3d reference_check / fidelity_score and the silhouette_fit session op."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from core_daemon import provider_login
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_env import install_session_stand_in  # noqa: E402
from glb_fixture import sample_glb  # noqa: E402
from test_fidelity import _renders, _shape, _sheet, _views  # noqa: E402


async def _call(server, name: str, args: dict) -> dict:
    res = await server.call_tool(name, args)
    blocks = res[0] if isinstance(res, tuple) else res
    return json.loads(blocks[0].text)


def test_reference_check_and_fidelity_score_over_mcp(tmp_path: Path):
    mcp = create_compact_mcp(Store(tmp_path / "store"))
    V = _shape()
    ref = _sheet(_views(V), tmp_path / "ref.png")

    chk = asyncio.run(_call(mcp, "model_3d", {"action": "reference_check", "params": {"ref_image_path": str(ref)}}))
    assert chk["ok"] is True, chk
    assert chk["data"]["verdict"] == "consistent"
    assert Path(chk["data"]["sheetPath"]).is_file()

    views = _renders(_views(_shape(stretch_l=1.08)), tmp_path / "r")
    sc = asyncio.run(_call(mcp, "model_3d", {"action": "fidelity_score", "params": {"ref_image_path": str(ref), "render_views": views}}))
    assert sc["ok"] is True, sc
    data = sc["data"]
    for key in ("geometryScore", "appearanceScore", "structureScore", "overallScore", "hints", "axesLegend", "reference"):
        assert key in data
    assert data["geometryScore"] < 95.0
    assert Path(data["sheetPath"]).is_file()


def test_fidelity_mcp_validation(tmp_path: Path):
    mcp = create_compact_mcp(Store(tmp_path / "store"))
    ref = _sheet(_views(_shape()), tmp_path / "ref.png")
    no_views = asyncio.run(_call(mcp, "model_3d", {"action": "fidelity_score", "params": {"ref_image_path": str(ref)}}))
    assert no_views["ok"] is False
    unc = asyncio.run(_call(mcp, "model_3d", {"action": "reference_check", "params": {"ref_image_path": r"\\attacker\share\x.png"}}))
    assert unc["ok"] is False
    no_ref = asyncio.run(_call(mcp, "model_3d", {"action": "blender_session", "params": {"op": "silhouette_fit", "session_id": "s1"}}))
    assert no_ref["ok"] is False


@pytest.mark.parametrize("base_source", [*provider_login.SITES, "tripod", None])
def test_a_base_model_keeps_the_website_it_came_from(tmp_path: Path, monkeypatch, base_source):
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    ref = _sheet(_views(_shape()), tmp_path / "ref.png")
    base = tmp_path / "base.glb"
    base.write_bytes(sample_glb())
    renders = _renders(_views(_shape()), tmp_path / "r")
    install_session_stand_in(monkeypatch, {**renders, "iso": renders["side"]}, base)
    out = asyncio.run(_call(mcp, "model_3d", {"action": "reference_to_3d", "params": {
        "session_id": "s1", "ref_4view_path": str(ref), "base_glb_path": str(base), "target_length": 1.5,
        "construction_views": ["iso"], "bake_export": False, **({"base_source": base_source} if base_source else {})}}))
    assert out["ok"] is True, out
    source = base_source if base_source in provider_login.SITES else "mcp"
    assert out["data"]["asset"]["source"] == source
    listed = asyncio.run(_call(mcp, "assets", {"action": "list", "source": source}))
    assert out["data"]["asset"]["id"] in json.dumps(listed["data"])
    assert out["data"]["baseSource"] == (base_source or "external") and out["data"]["baseSource"] in out["data"]["asset"]["tags"]
