"""Game-ready delivery in a real Blender: budget, quad retopology, LODs, colliders and the re-imported formats."""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import blender
from core_daemon.deliver import compute_texture_size, deliver_session
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from joint_fixtures import trolley



@pytest.mark.parametrize("longest, density, ceiling, size", [
    (0.85, 1024, 4096, 1024),  # 870.4 pixels go to the nearest power of two
    (8.0, 1024, 4096, 4096),
    (8.0, 512, 512, 512),
    (0.05, 1024, 4096, 256),
])
def test_texture_size_is_a_power_of_two_between_256_and_the_ceiling(longest, density, ceiling, size) -> None:
    assert compute_texture_size(longest, density, ceiling) == size


@pytest.mark.blender
def test_deliver_fails_when_quadriflow_cannot_solve(monkeypatch, tmp_path: Path) -> None:
    """No silent switch to another remesher: if every Quadriflow attempt fails, deliver fails and says why."""
    real = blender.run

    def _fail_quadriflow(script: Path, *args, **kwargs):
        if script.name == "blender_refine.py":
            raise blender.BlenderError("Quadriflow failed to solve")
        return real(script, *args, **kwargs)

    monkeypatch.setattr(blender, "run", _fail_quadriflow)
    store = Store(tmp_path / "data")
    with pytest.raises(Problem) as exc:
        deliver_session(store, "m5_qf_fail", source_path=trolley(tmp_path / "trolley.glb"), category="large_prop",
                        platform="pc", formats=["glb"], target_length=0.85)
    assert exc.value.status == 500
    msg = str(exc.value)
    assert "Quadriflow 四边面重拓扑全部失败" in msg and "第3次" in msg
    assert not list((store.root / "deliverables").glob("*/*.glb"))


@pytest.mark.blender
def test_deliver_all_formats_and_engine_presets(tmp_path: Path) -> None:
    """Every engine and format of a multi-part prop, on the free plan: no format or engine is locked (docs/PRICING.md)."""
    source = trolley(tmp_path / "trolley.glb")
    store = Store(tmp_path / "data")
    tool = create_compact_mcp(store)._tool_manager.get_tool("model_3d")
    res = asyncio.run(tool.fn(action="blender_session", params={
        "session_id": "m5_gen_deliver", "op": "deliver", "base_glb_path": str(source), "name": "GenDeliverTest",
        "category": "large_prop", "platform": "pc", "engines": ["generic", "unreal", "unity", "godot"],
        "formats": ["glb", "fbx", "obj", "usd", "blend"], "collision": True, "target_length": 0.85}))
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
