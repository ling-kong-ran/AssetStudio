"""Regression & failure-propagation tests for BACKEND pass-2 cleanup:
- Single canonical parameter spelling (MCP snake_case, JSON specs camelCase).
- Lowercase forward_axis ('-y', '+y', '+x', '-x') matching blender_session_runner.
- Silent fallbacks replaced with explicit errors or recorded warnings/errors.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from core_daemon import (
    agent_model_jobs,
    agent_skills,
    ai_keys,
    blueprint_vision,
    component_contracts,
    component_steps,
    fidelity,
    game_bundle,
    paid_export,
    production,
    reference_jobs,
    stage_quality,
    ui_vector,
)
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.model3d import agent_step, deliver_steps
from glb_fixture import sample_glb


def _make_4view(path: Path) -> Path:
    im = Image.new("RGB", (512, 384), (245, 245, 248))
    for ox, oy in ((0, 0), (256, 0), (0, 192), (256, 192)):
        for y in range(oy + 40, oy + 150):
            for x in range(ox + 60, ox + 196):
                im.putpixel((x, y), (72, 118, 168))
    im.save(path)
    return path


def _call_mcp(mcp: Any, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    tool = mcp._tool_manager.get_tool(tool_name)
    assert tool is not None
    return asyncio.run(tool.fn(**args))


def test_mcp_blueprint_analyze_single_spelling_and_lowercase_forward_axis(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    ref_p = _make_4view(tmp_path / "sheet.png")

    # All four canonical lowercase axes are accepted and echoed unchanged.
    for axis in ("-y", "+y", "+x", "-x"):
        res = _call_mcp(
            mcp,
            "model_3d",
            {
                "action": "blueprint_analyze",
                "params": {
                    "ref_image_path": str(ref_p),
                    "samples": 17,
                    "target_length": 3.5,
                    "forward_axis": axis,
                    "forward_origin": -1.75,
                },
            },
        )
        assert res["ok"] is True, res
        cf = res["data"]["semanticAnchors"]["coordinateFrame"]
        assert cf == {"targetLength": 3.5, "forwardAxis": axis, "forwardOrigin": -1.75, "zOrigin": 0.0}

    # Uppercase or Z-axis values are rejected with 422.
    for bad in ("+Y", "-Y", "+Z", "-Z", "+z"):
        bad_res = _call_mcp(
            mcp,
            "model_3d",
            {
                "action": "blueprint_analyze",
                "params": {"ref_image_path": str(ref_p), "forward_axis": bad},
            },
        )
        assert bad_res["ok"] is False
        assert bad_res["error"]["code"] == "HTTP_422"

    # Non-canonical camelCase spellings (refImagePath, targetLength, forwardAxis) are NOT accepted.
    wrong_ref = _call_mcp(
        mcp,
        "model_3d",
        {"action": "blueprint_analyze", "params": {"refImagePath": str(ref_p)}},
    )
    assert wrong_ref["ok"] is False

    # Passing only camelCase targetLength / forwardAxis does NOT override defaults.
    camel_only = _call_mcp(
        mcp,
        "model_3d",
        {
            "action": "blueprint_analyze",
            "params": {"ref_image_path": str(ref_p), "targetLength": 9.0, "forwardAxis": "-x"},
        },
    )
    assert camel_only["ok"] is True
    cf_default = camel_only["data"]["semanticAnchors"]["coordinateFrame"]
    assert cf_default["targetLength"] == 2.0
    assert cf_default["forwardAxis"] == "+y"


def test_mcp_blender_session_base_glb_spec_passes_forward_axis_unchanged(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    glb = tmp_path / "base.glb"
    glb.write_bytes(sample_glb())
    recorded: list[dict[str, Any]] = []

    def _fake_runner(script_name: str, args: list[str], **_kw):
        req_p = Path(args[1])
        meta_p = Path(args[2])
        recorded.append(json.loads(req_p.read_text(encoding="utf-8")))
        meta_p.write_text(json.dumps({"ok": True, "meshCount": 1, "triangles": 12}), encoding="utf-8")

    monkeypatch.setattr(production, "_run_blender_script", _fake_runner)

    res = _call_mcp(
        mcp,
        "model_3d",
        {
            "action": "blender_session",
            "params": {
                "op": "init",
                "session_id": "fwd_test",
                "base_glb_path": str(glb),
                "target_length": 4.2,
                "forward_axis": "-y",
            },
        },
    )
    assert res["ok"] is True, res
    assert recorded and recorded[0]["base_glb_spec"]["forwardAxis"] == "-y"
    assert recorded[0]["base_glb_spec"]["targetLength"] == 4.2

    bad = _call_mcp(
        mcp,
        "model_3d",
        {
            "action": "blender_session",
            "params": {
                "op": "init",
                "session_id": "fwd_bad",
                "base_glb_path": str(glb),
                "forward_axis": "+Y",
            },
        },
    )
    assert bad["ok"] is False
    assert bad["error"]["code"] == "HTTP_422"


def test_agent_skills_rejects_unknown_scope_and_aliases(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    with pytest.raises(Problem) as err:
        agent_skills.record_lesson_from_mcp(
            store,
            {
                "skill": "assetstudio-modeling",
                "situation": "testing scope validation",
                "lesson": "reject invalid scope",
                "scope": "global",
            },
        )
    assert err.value.status == 422
    assert "scope" in str(err.value)

    # Alias 'name' instead of canonical 'skill' fails validation.
    with pytest.raises(Problem) as alias_err:
        agent_skills.record_lesson_from_mcp(
            store,
            {
                "name": "assetstudio-modeling",
                "situation": "testing single spelling",
                "lesson": "reject name alias",
            },
        )
    assert alias_err.value.status == 422


def test_agent_model_jobs_rejects_corrupt_snips_and_reference_image(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    monkeypatch.setattr(agent_model_jobs, "resolve_cli", lambda _s, _c=None: ("claude", "/usr/bin/true"))
    monkeypatch.setattr(agent_model_jobs.agent_cli, "require_cli_allowed", lambda _s, _c: None)

    with pytest.raises(Problem) as ref_err:
        agent_model_jobs.refine_model_with_cli(
            store,
            instruction="tighten bevels",
            reference_image_base64="not-valid-base64!!!",
            mcp_port=8765,
        )
    assert ref_err.value.status == 422

    with pytest.raises(Problem) as snip_err:
        agent_model_jobs.refine_model_with_cli(
            store,
            instruction="tighten bevels",
            snips=[{"label": "corner", "imageDataUrl": "data:image/png;base64,!!!corrupt!!!"}],
            mcp_port=8765,
        )
    assert snip_err.value.status == 422

    # _session_id_for_round accepts canonical snake_case session_id only.
    assert agent_model_jobs._session_id_for_round({"session_id": "sess_a"}, "fallback") == "sess_a"
    assert agent_model_jobs._session_id_for_round({"sessionId": "sess_b"}, "fallback") == "fallback"


def test_ai_keys_rejects_invalid_image_size_format(monkeypatch) -> None:
    monkeypatch.setattr(ai_keys, "_http_post_json", lambda *_a, **_kw: pytest.fail("must validate size before HTTP"))
    for bad in ("bad_size", "abcxdef", "0x1024"):
        with pytest.raises(Problem) as err:
            ai_keys.generate_image_direct(
                protocol="gemini_image",
                base_url="https://generativelanguage.googleapis.com",
                api_key="fake-key",
                model="gemini-2.5-flash-image",
                prompt="red lantern",
                size=bad,
            )
        assert err.value.status == 422


def test_component_contracts_corrupt_budgets_raises(tmp_path: Path, monkeypatch) -> None:
    bad = tmp_path / "bad_budgets.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(component_contracts, "_budgets_file", lambda: bad)
    with pytest.raises(ValueError):
        component_contracts.load_parallel_thresholds()


def test_component_steps_inspect_glb_textures_raises_on_corrupt_glb(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.glb"
    corrupt.write_bytes(b"NOT_A_GLB")
    with pytest.raises(Exception):
        component_steps._inspect_glb_texture_sizes(corrupt)


def test_fidelity_load_construction_record_raises_on_corrupt_json(tmp_path: Path) -> None:
    sess = tmp_path / "sess"
    sess.mkdir()
    (sess / "construction.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        fidelity.load_construction_record(sess)


def test_game_bundle_material_mapping_propagates_errors(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.glb"
    corrupt.write_bytes(b"NOT_A_GLB")
    with pytest.raises(Exception):
        game_bundle._material_mapping(corrupt)


def test_stage_quality_no_medium_prop_fallback(tmp_path: Path) -> None:
    glb = tmp_path / "unit.glb"
    glb.write_bytes(sample_glb())

    # Without category or max_triangles, topology skips triangle_budget instead of inventing medium_prop.
    topo = stage_quality.check_topology(glb, require_closed=False)
    assert topo["metrics"]["category"] is None
    assert topo["metrics"]["triangleBudget"] is None
    assert all(c["name"] != "triangle_budget" for c in topo["checks"])

    # With explicit category, triangle_budget IS checked.
    topo_cat = stage_quality.check_topology(glb, category="small_prop", require_closed=False)
    assert topo_cat["metrics"]["category"] == "small_prop"
    assert any(c["name"] == "triangle_budget" for c in topo_cat["checks"])

    # Unknown platform in check_uvs raises Problem(422) instead of substituting medium_prop.
    with pytest.raises(Problem) as err:
        stage_quality.check_uvs(glb, platform="arcade")
    assert err.value.status == 422


def test_reference_jobs_start_concept_requires_category_when_platform_given(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    img = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), (120, 140, 180)).save(img)

    with pytest.raises(Problem) as err:
        reference_jobs.start_concept(store, source_path=img, platform="pc")
    assert err.value.status == 422


def test_asset_export_request_has_no_medium_prop_default() -> None:
    req = production.AssetExportRequest()
    assert req.category is None


def test_ui_vector_apply_operations_rejects_dual_spellings(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    doc = ui_vector.create_project(store, name="HUD", template_id="combat_hud", theme_id="tactical_slate")["document"]
    pid = doc["projectId"]

    # Alias 'type' instead of 'op' is rejected.
    with pytest.raises(Problem):
        ui_vector.apply_operations(store, [{"type": "apply_theme", "themeId": "cyber_neon"}], project_id=pid)

    # Snake-case 'theme_id' instead of camelCase 'themeId' is rejected.
    with pytest.raises(Problem):
        ui_vector.apply_operations(store, [{"op": "apply_theme", "theme_id": "cyber_neon"}], project_id=pid)

    # Canonical camelCase works.
    res = ui_vector.apply_operations(store, [{"op": "apply_theme", "themeId": "cyber_neon"}], project_id=pid)
    assert res["document"]["themeId"] == "cyber_neon"


def test_agent_step_keep_chosen_raises_on_invalid_output_json(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    work = tmp_path / "work"
    work.mkdir()
    glb = work / "output.glb"
    glb.write_bytes(sample_glb())

    (work / "output.json").write_text(json.dumps({"assetId": "glb-does-not-exist"}), encoding="utf-8")
    with pytest.raises(Problem) as err:
        agent_step._keep_chosen(store, work, glb)
    assert err.value.status == 422


def test_paid_export_vfx_volume_presets_propagates_corrupt_volume_layer() -> None:
    bad_item = {"graph": {"layers": [{"medium": {"mode": "volume", "volume": 12345}}]}}
    # Corrupt non-string volume field must not be silently swallowed.
    with pytest.raises(Exception):
        paid_export._vfx_volume_presets(bad_item)
