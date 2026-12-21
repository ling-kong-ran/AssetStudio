"""Tests for M5: game-ready asset delivery (budget, quad retopo, LODs, colliders, multi-format & re-import QA)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import commercial
from core_daemon.deliver import compute_texture_size, deliver_session, load_game_budgets, resolve_budget
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from blender_env import has_blender
from cloud_fixture import offline_licence

_HAS_BLENDER = has_blender()
_MODELS = Path(__file__).resolve().parents[2] / "bridges" / "builtin_models"
# Multi-part hard-surface prop that Quadriflow solves (7 parts, like an agent's part-by-part model).
_BUILTIN_DELIVER = _MODELS / "cannon_01.glb"


def test_game_budgets_json_and_texel_size() -> None:
    data = load_game_budgets()
    assert "categories" in data
    b_pc = resolve_budget("large_prop", "pc")
    b_mob = resolve_budget("small_prop", "mobile")
    assert b_pc["maxTriangles"] == 25000
    assert b_mob["maxTriangles"] == 800
    assert b_mob["lodLevels"] == [1.0, 0.5]
    assert b_pc["lodLevels"] == [1.0, 0.5, 0.25, 0.1]
    # 0.85 m * 1024 px/m = 870.4 -> nearest power of 2 = 1024
    assert compute_texture_size(0.85, b_pc["texelDensity"], b_pc["texMax"]) == 1024
    # PC large_prop allows 4096; clamp large objects to texMax=4096
    assert b_pc["texMax"] == 4096
    assert compute_texture_size(8.0, b_pc["texelDensity"], b_pc["texMax"]) == 4096
    # PC every category from medium_prop upward allows 4096; mobile keeps lower ceilings
    for cat in ("medium_prop", "large_prop", "weapon", "vehicle", "character", "architecture"):
        assert resolve_budget(cat, "pc")["texMax"] == 4096
    assert resolve_budget("small_prop", "pc")["texMax"] == 1024
    assert resolve_budget("medium_prop", "mobile")["texMax"] == 1024
    assert resolve_budget("large_prop", "mobile")["texMax"] == 1024
    assert compute_texture_size(8.0, b_mob["texelDensity"], b_mob["texMax"]) == 512
    # Architecture budget is realistic for building-sized objects (above vehicle 60k)
    b_arch_pc = resolve_budget("architecture", "pc")
    b_arch_mob = resolve_budget("architecture", "mobile")
    assert b_arch_pc["maxTriangles"] == 80000
    assert b_arch_mob["maxTriangles"] == 20000
    assert b_arch_mob["texMax"] == 2048
    assert b_arch_pc["lodLevels"] == [1.0, 0.5, 0.25, 0.1, 0.05]


def _set_plan(store: Store, plan: str) -> None:
    # The plan comes from a signed licence; the cached plan field alone grants nothing.
    offline_licence(store, plan)


@pytest.mark.parametrize(
    "engines,formats",
    [(["generic"], ["fbx"]), (["generic"], ["usd"]), (["unreal"], ["glb"]), (["generic", "unity"], None)],
)
def test_free_plan_can_request_engine_presets(tmp_path: Path, engines, formats) -> None:
    """Features are not locked by plan (docs/PRICING.md): the request passes and stops at the missing source file."""
    store = Store(tmp_path / "data")
    _set_plan(store, "free")
    with pytest.raises(Problem) as exc:
        deliver_session(store, "free_s", category="large_prop", engines=engines, formats=formats)
    assert exc.value.status == 404


def test_free_plan_default_formats_skip_engine_only(tmp_path: Path) -> None:
    """Unspecified formats on the free plan fall back to GLB / OBJ / .blend instead of failing."""
    store = Store(tmp_path / "data")
    _set_plan(store, "free")
    # Passes the entitlement gate and stops at the missing source file (no Blender needed).
    with pytest.raises(Problem) as exc:
        deliver_session(store, "free_s", category="large_prop")
    assert exc.value.status == 404


@pytest.mark.skipif(not _HAS_BLENDER, reason="Blender executable not available")
@pytest.mark.skipif(not _BUILTIN_DELIVER.is_file(), reason="Built-in cannon_01.glb not found")
def test_deliver_fails_when_quadriflow_cannot_solve(monkeypatch, tmp_path: Path) -> None:
    """No silent switch to another remesher: if every Quadriflow attempt fails, deliver fails and says why."""
    from core_daemon import deliver as deliver_mod

    orig_script = deliver_mod._run_blender_script

    def _fail_quadriflow(script_name: str, *args, **kwargs):
        if script_name == "blender_refine.py":
            raise RuntimeError("Quadriflow failed to solve")
        return orig_script(script_name, *args, **kwargs)

    monkeypatch.setattr(deliver_mod, "_run_blender_script", _fail_quadriflow)
    store = Store(tmp_path / "data")
    _set_plan(store, "commercial")
    with pytest.raises(Problem) as exc:
        deliver_session(store, "m5_qf_fail", source_path=_BUILTIN_DELIVER, category="large_prop",
                        platform="pc", formats=["glb"], target_length=0.85)
    assert exc.value.status == 500
    msg = str(exc.value)
    assert "Quadriflow 四边面重拓扑全部失败" in msg and "第3次" in msg
    assert not list((store.root / "deliverables").glob("*/*.glb"))


@pytest.mark.skipif(not _HAS_BLENDER, reason="Blender executable not available")
@pytest.mark.skipif(not _BUILTIN_DELIVER.is_file(), reason="Built-in cannon_01.glb not found")
def test_deliver_all_formats_and_engine_presets(tmp_path: Path) -> None:
    """Run full M5 deliver on a built-in multi-part prop across all engines & formats."""
    store = Store(tmp_path / "data")
    _set_plan(store, "commercial")  # engine presets / FBX / USD are a member entitlement
    mcp = create_compact_mcp(store)

    async def _run():
        tool = mcp._tool_manager.get_tool("model_3d")
        assert tool is not None
        return await tool.fn(
            action="blender_session",
            params={
                "session_id": "m5_gen_deliver",
                "op": "deliver",
                "base_glb_path": str(_BUILTIN_DELIVER),
                "name": "GenDeliverTest",
                "category": "large_prop",
                "platform": "pc",
                "engines": ["generic", "unreal", "unity", "godot"],
                "formats": ["glb", "fbx", "obj", "usd", "blend"],
                "collision": True,
                "target_length": 0.85,
            },
        )

    res = asyncio.run(_run())
    assert res["ok"] is True, res
    data = res["data"]
    assert data["ok"] is True
    assert data["assetId"]

    lod0 = data["lod0"]
    assert lod0["quadRatio"] >= 0.99, f"Expected LOD0 quadRatio >= 0.99, got {lod0}"
    assert data["retopo"]["triggered"] is True
    assert all("error" not in a for a in data["retopo"]["attempts"][-1:])  # solved by Quadriflow
    assert lod0["longest"] == pytest.approx(0.85, rel=0.005)
    # Within budget OR explicitly reported with overBudgetPct + reason
    budget_max = data["budget"]["maxTriangles"]
    if lod0["triangles"] > budget_max:
        assert data["overBudgetPct"] > 0
        assert data["overBudgetReason"]

    files = data["files"]
    assert len(files) == 4 * 5  # 4 engines x 5 formats
    by_key = {(f["engine"], f["format"]): f for f in files}

    for (eng, fmt), item in by_key.items():
        assert item["passed"] is True, f"{eng}/{fmt} failed: {item}"
        assert item["path"] and Path(item["path"]).is_file()
        assert item["check"]["passed"] is True
        if fmt == "obj" or eng == "godot":
            assert item["lodCount"] == 1
        else:
            assert item["lodCount"] == 4

    # Unreal FBX preserves LodGroup custom property
    ue_fbx = by_key[("unreal", "fbx")]
    assert ue_fbx["check"]["hasLodGroup"] is True
    assert ue_fbx["colliderCount"] >= 1

    # Verify Unreal DirectX normal G-channel is exact inverse (255 - G) of generic OpenGL normal
    gen_nrm_p = Path(by_key[("generic", "glb")]["textures"]["normal"])
    ue_nrm_p = Path(by_key[("unreal", "fbx")]["textures"]["normal_dx"])
    gen_nrm = np.asarray(Image.open(gen_nrm_p).convert("RGB"))
    ue_nrm = np.asarray(Image.open(ue_nrm_p).convert("RGB"))
    assert gen_nrm.shape == ue_nrm.shape
    assert np.array_equal(ue_nrm[:, :, 0], gen_nrm[:, :, 0])
    assert np.array_equal(ue_nrm[:, :, 1], 255 - gen_nrm[:, :, 1])
    assert np.array_equal(ue_nrm[:, :, 2], gen_nrm[:, :, 2])

    # Verify Unity MetallicSmoothness RGBA channels (A == 255 - Roughness)
    gen_rough = np.asarray(Image.open(by_key[("generic", "glb")]["textures"]["roughness"]).convert("L"))
    unity_ms = np.asarray(Image.open(by_key[("unity", "fbx")]["textures"]["metallic_smoothness"]).convert("RGBA"))
    assert np.array_equal(unity_ms[:, :, 3], 255 - gen_rough)
