"""model_3d reference_check, fidelity_score and reference_to_3d, and the construction views a Blender session records."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from blender_env import install_session_stand_in
from glb_fixture import sample_glb

from core_daemon import provider_login
from core_daemon.fidelity import (
    load_construction_record,
    load_construction_views,
    merge_construction_views,
    record_construction_views,
)
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from test_fidelity import _renders, _shape, _sheet, _views


def _call(store: Store, action: str, tool: str = "model_3d", **params) -> dict:
    res = asyncio.run(create_compact_mcp(store).call_tool(tool, {"action": action, "params": params}))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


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


def test_a_session_that_modelled_nothing_scores_like_no_session(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    ref = str(_sheet(_views(_shape()), tmp_path / "ref.png"))
    checked = _call(store, "reference_check", ref_image_path=ref)
    assert checked["ok"] is True and checked["data"]["verdict"] == "consistent", checked
    assert Path(checked["data"]["sheetPath"]).is_file()

    renders = _renders(_views(_shape(stretch_l=1.08)), tmp_path / "r")
    plain = _call(store, "fidelity_score", ref_image_path=ref, render_views=renders)
    fresh = _call(store, "fidelity_score", ref_image_path=ref, render_views=renders, session_id="fresh_s")
    assert plain["ok"] is True and fresh["ok"] is True
    plain, fresh = plain["data"], fresh["data"]
    assert {"geometryScore", "appearanceScore", "structureScore", "overallScore", "hints", "axesLegend", "reference"} <= set(plain)
    assert plain["geometryScore"] < 95.0 and Path(plain["sheetPath"]).is_file()
    assert fresh["constructionViews"] == fresh["heldOutViews"] == []
    assert fresh["overallScore"] == plain["overallScore"]
    assert {fresh["perView"][v]["role"] for v in ("top", "side", "front")} == {"unspecified"}


def test_fidelity_score_with_session_id_enforces_recorded_construction_views(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    recorded = ["top", "side", "front"]
    record_construction_views(store.root / "blender_sessions" / "tracked_s", "voxel_carve", recorded)
    renders = _renders(_views(_shape()), tmp_path / "r")
    # The front image stands in for a fitted iso render.
    renders["iso"] = renders["front"]
    sc = _call(store, "fidelity_score", ref_image_path=str(_sheet(_views(_shape()), tmp_path / "ref.png")),
               render_views=renders, session_id="tracked_s", iso_camera_fitted=True, construction_views=[])
    assert sc["ok"] is True, sc
    data = sc["data"]
    assert data["constructionViews"] == recorded and data["heldOutViews"] == ["iso"]
    assert {data["perView"][v]["role"] for v in recorded} == {"construction"}
    assert data["perView"]["iso"]["role"] == "held_out"
    # The headline score is the held-out view's alone.
    assert data["overallScore"] == pytest.approx(data["perView"]["iso"]["overall"], abs=0.05)


def test_missing_inputs_and_network_paths_are_refused(tmp_path: Path) -> None:
    store = Store(tmp_path / "store")
    ref = str(_sheet(_views(_shape()), tmp_path / "ref.png"))
    assert _call(store, "fidelity_score", ref_image_path=ref)["ok"] is False
    assert _call(store, "reference_check", ref_image_path=r"\\attacker\share\x.png")["ok"] is False
    assert _call(store, "blender_session", op="silhouette_fit", session_id="s1")["ok"] is False


@pytest.mark.parametrize("base_source", [next(iter(provider_login.SITES)), "tripod", None])
def test_a_base_model_keeps_the_website_it_came_from(tmp_path: Path, monkeypatch, base_source) -> None:
    store = Store(tmp_path / "store")
    base = tmp_path / "base.glb"
    base.write_bytes(sample_glb())
    renders = _renders(_views(_shape()), tmp_path / "r")
    install_session_stand_in(monkeypatch, {**renders, "iso": renders["side"]}, base)
    built = _call(store, "reference_to_3d", session_id="s1", ref_4view_path=str(_sheet(_views(_shape()), tmp_path / "ref.png")),
                  base_glb_path=str(base), target_length=1.5, construction_views=["iso"], bake_export=False,
                  **({"base_source": base_source} if base_source else {}))
    assert built["ok"] is True, built
    asset, said = built["data"]["asset"], built["data"]["baseSource"]
    source = base_source if base_source in provider_login.SITES else "mcp"
    assert asset["source"] == source and said == (base_source or "external") and said in asset["tags"]
    assert asset["id"] in json.dumps(_call(store, "list", tool="assets", source=source)["data"])
