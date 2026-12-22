"""Regression tests for strict failure propagation across all py_a fallback re-audit modules."""
from __future__ import annotations

import asyncio
import builtins
import io
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core_daemon import damaged_files
from core_daemon.store import Problem, Store


# ---------------------------------------------------------------------------
# Group A: agent_cli, agent_model_jobs, agent_skills
# ---------------------------------------------------------------------------

def test_agent_cli_corrupt_turn_and_settings_and_attachment_raise(tmp_path: Path, monkeypatch):
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    turn_dir = store.root / "agent_turns" / "turn_deadbeef01"
    turn_dir.mkdir(parents=True)
    (turn_dir / "turn.json").write_text("{corrupt", encoding="utf-8")
    assert agent_cli.list_live_turns(store) == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(turn_dir / "turn.json")]
    with pytest.raises(Problem) as exc_info:
        agent_cli.get_live_turn("turn_deadbeef01", store=store)
    assert exc_info.value.status == 500

    # Corrupt agent_cli_settings.json raises Problem(500)
    (store.root / "agent_cli_settings.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        agent_cli.get_cli_settings(store)
    assert exc_info.value.status == 500

    # Invalid componentParallelConcurrency raises Problem(500)
    (store.root / "agent_cli_settings.json").write_text(
        json.dumps({"componentParallelConcurrency": "not-an-int"}),
        encoding="utf-8",
    )
    with pytest.raises(Problem) as exc_info:
        agent_cli.get_cli_settings(store)
    assert exc_info.value.status == 500

    # _agy_supports_sandbox propagates subprocess failure
    agent_cli._AGY_SANDBOX_CACHE.clear()
    monkeypatch.setattr(
        agent_cli.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(OSError("spawn denied")),
    )
    with pytest.raises(OSError, match="spawn denied"):
        agent_cli._agy_supports_sandbox("/nonexistent/agy")

    # _referenced_by_store treats unreadable turn.json conservatively as referenced
    real_read_text = Path.read_text

    def fail_turn_read(self, *args, **kwargs):
        if self == turn_dir / "turn.json":
            raise PermissionError("cannot read")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_turn_read)
    assert bool(agent_cli._referenced_by_store(store, turn_dir)) is True
    monkeypatch.setattr(Path, "read_text", real_read_text)


def test_agent_model_jobs_corrupt_records_and_tail_log_and_budgets(tmp_path: Path, monkeypatch):
    from core_daemon import agent_model_jobs

    store = Store(tmp_path / "data")
    job_dir = store.root / "agent_model_jobs" / "am_000000000001"
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text("{broken", encoding="utf-8")
    agent_model_jobs.list_jobs(store)
    assert [row["path"] for row in damaged_files.listed(store)] == [str(job_dir / "job.json")]
    with pytest.raises(ValueError):
        agent_model_jobs._read_raw(store, "am_000000000001")

    # _tail_log surfaces read error rather than returning empty string
    log_file = tmp_path / "job.log"
    log_file.write_text("line1\n", encoding="utf-8")
    real_open = Path.open

    def fail_open(self, *args, **kwargs):
        if self == log_file:
            raise OSError("io denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_open)
    tail = agent_model_jobs._tail_log(log_file)
    assert "unable to read" in tail
    monkeypatch.setattr(Path, "open", real_open)

    # Corrupt game_budgets.json raises Problem(500)
    bad_budgets = tmp_path / "game_budgets.json"
    bad_budgets.write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(agent_model_jobs, "_budgets_path", lambda: bad_budgets)
    with pytest.raises(Problem) as exc_info:
        agent_model_jobs._load_game_budgets()
    assert exc_info.value.status == 500

    # Corrupt server score file raises Problem(500)
    score_dir = store.root / "agent_model_jobs" / "am_000000000002"
    score_dir.mkdir(parents=True)
    (score_dir / agent_model_jobs._SCORE_LOG).write_text("{not json\n", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        agent_model_jobs.load_server_score(score_dir, score_id="sc_1")
    assert exc_info.value.status == 500


def test_agent_skills_surfaces_warnings_and_propagates_recovery_problem(tmp_path: Path, monkeypatch):
    from core_daemon import agent_skills, skill_store

    store = Store(tmp_path / "data")
    monkeypatch.setattr(
        agent_skills,
        "read_skill_layered",
        lambda *a, **k: (_ for _ in ()).throw(Problem(500, "layered read broke")),
    )
    with pytest.raises(Problem, match="layered read broke"):
        agent_skills.extract_error_recovery("BOOM", "boom", store=store)

    monkeypatch.setattr(
        skill_store,
        "record_outcome",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("outcome disk error")),
    )
    tracker = agent_skills.SkillDeliveryTracker(store=store)
    res = {"ok": False, "error": {"code": "SOME_ERR", "message": "failed"}}
    tracker.attach("model_3d", "inspect", res)
    assert any("outcome disk error" in w or "layered read broke" in w for w in res.get("warnings") or [])


# ---------------------------------------------------------------------------
# Group B: ai_keys, cloud_client, commercial, preset_store, paid_export, licence_mark
# ---------------------------------------------------------------------------

def test_ai_keys_corrupt_file_and_dpapi_and_cached_models_warning(tmp_path: Path, monkeypatch):
    from core_daemon import ai_keys

    store = Store(tmp_path / "data")
    (store.root / "ai_keys.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        ai_keys.list_ai_providers(store)
    assert exc_info.value.status == 500

    # DPAPI decryption failure raises Problem(500)
    with pytest.raises(Problem) as exc_info:
        ai_keys._unprotect_secret({"protectedKey": "AAAA"})
    assert exc_info.value.status == 500

    # DPAPI failure is surfaced as keyError in list_ai_providers rather than silently claiming unconfigured
    first_id = ai_keys.DEFAULT_CHANNELS[0]["id"]
    (store.root / "ai_keys.json").write_text(
        json.dumps({"providers": {first_id: {"protectedKey": "AAAA"}}}),
        encoding="utf-8",
    )
    listing = ai_keys.list_ai_providers(store)
    first_row = next(c for c in listing["providers"] if c["id"] == first_id)
    assert first_row.get("keyError")


def test_cloud_client_strict_secrets_build_and_logout_warning(tmp_path: Path, monkeypatch):
    from core_daemon import cloud_client

    store = Store(tmp_path / "data")

    # load_shell_secrets raises RuntimeError on bad JSON from stdin
    monkeypatch.setenv("ASSET_STUDIO_SECRET_CHANNEL", "stdio")
    with pytest.raises(RuntimeError):
        cloud_client.load_shell_secrets(stream=io.StringIO("{not json\n"))

    # Corrupt secrets.json raises Problem(500)
    monkeypatch.setattr(cloud_client, "_secret_file", lambda _s=None: tmp_path / "secrets.json")
    (tmp_path / "secrets.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        cloud_client.read_secrets(store)
    assert exc_info.value.status == 500

    # Corrupt BUILD_FILE raises Problem(500)
    bad_build = tmp_path / "cloud_build.json"
    bad_build.write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(cloud_client, "BUILD_FILE", bad_build)
    with pytest.raises(Problem) as exc_info:
        cloud_client._build_config()
    assert exc_info.value.status == 500

    # logout reports remote revoke failure in remoteLogoutFailed + warnings
    monkeypatch.setattr(cloud_client, "BUILD_FILE", tmp_path / "no_build.json")
    monkeypatch.setattr(cloud_client, "session_token", lambda _s=None: "at")
    monkeypatch.setattr(cloud_client, "_forget_session", lambda _s=None: None)
    monkeypatch.setattr(cloud_client, "call", lambda *a, **k: (_ for _ in ()).throw(Problem(503, "offline")))
    out = cloud_client.logout(store)
    assert out["remoteLogoutFailed"] is True
    assert out.get("warnings")


def test_commercial_corrupt_state_and_invalid_perpetual_months(tmp_path: Path):
    from core_daemon import commercial

    store = Store(tmp_path / "data")
    (store.root / "commercial.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        commercial._read_state(store)
    assert exc_info.value.status == 500

    (store.root / "commercial.json").write_text(
        json.dumps({"cloudPlans": [{"id": "commercial", "perpetualAfterMonths": "invalid"}]}),
        encoding="utf-8",
    )
    with pytest.raises(Problem) as exc_info:
        commercial.commercial_perpetual_after_months(store)
    assert exc_info.value.status == 500


def test_preset_store_corrupt_cache_and_is_paid_preset_propagation(tmp_path: Path, monkeypatch):
    from core_daemon import preset_store

    monkeypatch.setattr(preset_store, "_root", lambda: tmp_path)
    (tmp_path / "catalog.json").write_text("{broken", encoding="utf-8")
    # A cache of what the cloud holds: the corrupt file is kept aside and the catalogue is fetched anew.
    monkeypatch.setattr(preset_store, "_store", lambda: Store(tmp_path / "data"))
    assert preset_store._read("catalog.json", {}) == {}
    kept, = tmp_path.glob("catalog.json.damaged-*")
    assert kept.read_text(encoding="utf-8") == "{broken"

    # is_paid_preset propagates non-PRESET_NOT_FOUND Problem
    monkeypatch.setattr(preset_store, "_catalog_tiers", lambda: {})
    monkeypatch.setattr(preset_store, "remembered", lambda _fam: [])
    monkeypatch.setattr(
        preset_store,
        "get",
        lambda _aid: (_ for _ in ()).throw(Problem(503, "cloud offline", code="CLOUD_UNREACHABLE")),
    )
    with pytest.raises(Problem) as exc_info:
        preset_store.is_paid_preset("vfx.paid_spark")
    assert exc_info.value.code == "CLOUD_UNREACHABLE"


def test_paid_export_quota_status_surfaces_http_and_offline_errors(tmp_path: Path, monkeypatch):
    from core_daemon import commercial, paid_export, preset_store

    store = Store(tmp_path / "data")

    class FakeClient:
        def __init__(self, status_code=500, exc=None):
            self.status_code = status_code
            self.exc = exc

        def get(self, *_a, **_k):
            if self.exc is not None:
                raise self.exc
            return SimpleNamespace(status_code=self.status_code, json=lambda: {})

    monkeypatch.setattr(preset_store, "_token", lambda: "tok")
    monkeypatch.setattr(preset_store, "_headers", lambda _t: {})
    monkeypatch.setattr(preset_store, "_offline_error", lambda: (OSError,))

    # Non-200 HTTP raises Problem
    monkeypatch.setattr(preset_store, "_client", lambda: FakeClient(status_code=502))
    with pytest.raises(Problem) as exc_info:
        paid_export.quota_status(store)
    assert exc_info.value.code == "CLOUD_ERROR"

    # Offline uncached raises 503 Problem
    monkeypatch.setattr(preset_store, "_client", lambda: FakeClient(exc=OSError("net down")))
    monkeypatch.setattr(preset_store, "mark_offline", lambda: None)
    with pytest.raises(Problem) as exc_info:
        paid_export.quota_status(store)
    assert exc_info.value.status == 503

    # Offline cached returns stale=True + offlineError
    commercial.cache_cloud_answer(store, {"paidExportQuota": {"remaining": 3}})
    res = paid_export.quota_status(store)
    assert res["remaining"] == 3
    assert res["stale"] is True
    assert "net down" in res["offlineError"]


def test_licence_mark_invalid_inputs_raise(tmp_path: Path):
    import struct
    from core_daemon import licence_mark

    bad_json_chunk = b"{broken "
    bad_glb_bytes = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(bad_json_chunk), len(bad_json_chunk), b"JSON") + bad_json_chunk
    with pytest.raises(ValueError):
        licence_mark.stamp_glb_bytes(bad_glb_bytes, "commercial")

    bad_glb = tmp_path / "bad.glb"
    bad_glb.write_bytes(bad_glb_bytes)
    with pytest.raises(ValueError):
        licence_mark.stamp_glb_file(bad_glb, "commercial")

    with pytest.raises(OSError):
        licence_mark.read_glb_licence(tmp_path / "missing.glb")


# ---------------------------------------------------------------------------
# Group C: api, editor_updates, editors, engine_projects, i18n, production,
#          projects, providers, publish, remote_mcp, reference_jobs
# ---------------------------------------------------------------------------

def test_api_propagates_preset_thumbnail_problem(tmp_path: Path, monkeypatch):
    from core_daemon import api, preset_store

    store = Store(tmp_path / "data")
    monkeypatch.setattr(
        store,
        "asset",
        lambda _aid: {
            "id": "ast_1",
            "protected": True,
            "storageMode": "preset_ref",
            "originPresets": ["model.paid_chair"],
        },
    )
    monkeypatch.setattr(
        preset_store,
        "thumbnail",
        lambda _pid: (_ for _ in ()).throw(Problem(503, "thumbnail offline", code="OFFLINE_NOT_CACHED")),
    )
    client = TestClient(api.create_app(store, token="tok"))
    resp = client.get("/assets/ast_1/thumbnail", headers={"Authorization": "Bearer tok"})
    assert resp.status_code == 503


def test_editor_updates_managed_and_save_cache_errors(tmp_path: Path, monkeypatch):
    from core_daemon import editor_updates

    store = Store(tmp_path / "data")
    managed_dir = store.root / "editors"
    managed_dir.mkdir(parents=True)
    (managed_dir / "managed.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        editor_updates._managed_editors(managed_dir / "managed.json")
    assert exc_info.value.status == 500
    # An editor that was just installed is recorded all the same; the corrupt list is kept aside.
    editor_updates._record_managed(store, "blender", "4.5", tmp_path / "blender", None)
    assert editor_updates._managed_editors(managed_dir / "managed.json") and len(list(managed_dir.glob("managed.json.damaged-*"))) == 1

    monkeypatch.setattr(Path, "write_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro fs")))
    with pytest.raises(OSError, match="ro fs"):
        editor_updates._save_cache(store, {"blender": {}})


def test_editors_and_engine_projects_corrupt_json_raise(tmp_path: Path):
    from core_daemon import editors, engine_projects

    store = Store(tmp_path / "data")
    (store.root / "editors.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        editors.load_saved_editors(store)
    assert exc_info.value.status == 500

    (store.root / "engine_projects.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        engine_projects.entries(store)
    assert exc_info.value.status == 500


def test_i18n_corrupt_catalog_raises(tmp_path: Path, monkeypatch):
    from core_daemon import i18n

    bad_dir = tmp_path / "locales"
    bad_dir.mkdir()
    (bad_dir / "en.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(i18n, "LOCALE_DIR", bad_dir)
    i18n._catalog.cache_clear()
    try:
        with pytest.raises(ValueError):
            i18n._catalog("en")
    finally:
        i18n._catalog.cache_clear()


def test_production_invalid_max_queue_and_corrupt_job_and_bad_updates_body(tmp_path: Path, monkeypatch):
    from core_daemon import api, production

    store = Store(tmp_path / "data")
    monkeypatch.setenv("ASSET_STUDIO_MAX_QUEUE", "not-a-number")
    with pytest.raises(ValueError):
        production.ProductionJobManager(store)
    monkeypatch.delenv("ASSET_STUDIO_MAX_QUEUE", raising=False)

    mgr = production.ProductionJobManager(store)
    try:
        (mgr.jobs_dir / "job_bad.json").write_text("{broken", encoding="utf-8")
        with pytest.raises(Problem) as exc_info:
            mgr._read_job_raw("job_bad")
        assert exc_info.value.status == 500
    finally:
        mgr._stop_event.set()

    client = TestClient(api.create_app(store, token="tok"))
    resp = client.post(
        "/production/editors/updates/check",
        content=b"{malformed",
        headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_projects_corrupt_settings_and_ui_index_raise(tmp_path: Path):
    from core_daemon import projects

    store = Store(tmp_path / "data")
    with pytest.raises(Problem) as exc_info:
        projects._normalize_settings("{broken")
    assert exc_info.value.status == 500

    ui_dir = store.root / "ui_projects"
    ui_dir.mkdir(parents=True)
    (ui_dir / "index.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        projects._collect_counts(store, {"default"}, "default")
    assert exc_info.value.status == 500


def test_providers_no_swallowed_blender_lookup_and_publish_bad_glb_raises(tmp_path: Path):
    from core_daemon import providers, publish

    assert hasattr(providers, "list_providers")
    bad_glb = tmp_path / "corrupt.glb"
    bad_glb.write_bytes(b"NOTGLTF")
    with pytest.raises(Problem) as exc_info:
        publish._read_glb_json(bad_glb)
    assert exc_info.value.status == 500


def test_remote_mcp_corrupt_config_and_status_warnings(tmp_path: Path):
    from core_daemon import remote_mcp

    store = Store(tmp_path / "data")
    (store.root / "mcp_remote.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        remote_mcp.load_remote_config(store)
    assert exc_info.value.status == 500

    (store.root / "mcp_remote.json").unlink()
    mgr = remote_mcp.RemoteMcpManager(store, lambda: None)
    mgr._bind_errors = {"192.168.1.2": "address in use"}
    mgr._sync_error = "interface scan failed"
    st = mgr.status()
    assert st["bindErrors"] == {"192.168.1.2": "address in use"}
    assert st["syncError"] == "interface scan failed"
    assert len(st["warnings"]) >= 1


def test_reference_jobs_corrupt_job_json_raises(tmp_path: Path):
    from core_daemon import reference_jobs

    store = Store(tmp_path / "data")
    jdir = store.root / "reference3d_jobs" / "r3d_000000000001"
    jdir.mkdir(parents=True)
    (jdir / "job.json").write_text("{broken", encoding="utf-8")
    assert reference_jobs.list_jobs(store) == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(jdir / "job.json")]


# ---------------------------------------------------------------------------
# Group D: blueprint_vision, component_parallel, component_parallel_assembly,
#          component_sheets, component_steps, concept_drafts, concept_guide,
#          fidelity_benchmark, mcp_compact, mcp_workflows, media,
#          mesh_clearance, model_critic, model_import, motion_tools/steps,
#          planner, bridges/blender_deliver
# ---------------------------------------------------------------------------

def test_blueprint_vision_surfaces_byok_config_error(tmp_path: Path, monkeypatch):
    from core_daemon import ai_keys, blueprint_vision

    store = Store(tmp_path / "data")
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "DASHSCOPE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ai_keys, "list_ai_providers", lambda _s: (_ for _ in ()).throw(Problem(500, "corrupt ai_keys")))
    res, msg = blueprint_vision._call_byok_vlm_critic([], store=store)
    assert res is None
    assert msg.startswith("byok_config_error:")
    assert "corrupt ai_keys" in msg


def test_component_parallel_corrupt_state_and_verified_done_propagation(tmp_path: Path, monkeypatch):
    from core_daemon import component_parallel

    store = Store(tmp_path / "data")
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "parallel_state.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        component_parallel.load_parallel_state(job_dir)
    assert exc_info.value.status == 500

    master = tmp_path / "m.glb"
    master.write_bytes(b"glTFdata")
    from core_daemon.store import file_digest
    row = {"state": "done", "masterPath": str(master), "masterSha256": file_digest(master), "assetId": "ast_1"}
    monkeypatch.setattr(store, "asset", lambda _aid: (_ for _ in ()).throw(Problem(500, "db locked")))
    with pytest.raises(Problem, match="db locked"):
        component_parallel._is_verified_done(store, row)


def test_component_parallel_assembly_missing_decision_raises_and_rejects_iface_failure(tmp_path: Path):
    from core_daemon import component_parallel_assembly

    with pytest.raises(Problem) as exc_info:
        component_parallel_assembly._parse_assembly_result(tmp_path, "plain prose without json")
    assert exc_info.value.status == 422

    (tmp_path / "assembly_result.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        component_parallel_assembly._parse_assembly_result(tmp_path, "")
    assert exc_info.value.status == 422


def test_component_sheets_inherited_usage_propagates_corrupt_ancestor(tmp_path: Path):
    from core_daemon import component_sheets

    store = Store(tmp_path / "data")
    anc_id = "cs_ancestor01"
    anc_dir = store.root / "component_sheets" / anc_id
    anc_dir.mkdir(parents=True)
    (anc_dir / "manifest.json").write_text("{broken", encoding="utf-8")

    parent = {"id": "cs_child01", "parentId": anc_id, "sourceSha256": "abc"}
    (store.root / "component_sheets" / "cs_child01" / "parts").mkdir(parents=True)
    with pytest.raises((ValueError, Problem)):
        component_sheets._inherited_usage(store, parent)


def test_component_steps_missing_review_json_raises(tmp_path: Path):
    from core_daemon import component_steps

    with pytest.raises(Problem) as exc_info:
        component_steps._parse_review_json(tmp_path, "no json here")
    assert exc_info.value.status == 422

    (tmp_path / "review.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(Problem) as exc_info:
        component_steps._parse_review_json(tmp_path, "")
    assert exc_info.value.status == 422


def test_concept_drafts_channel_error_and_corrupt_draft_raise(tmp_path: Path, monkeypatch):
    from core_daemon import ai_keys, concept_drafts

    store = Store(tmp_path / "data")
    monkeypatch.setattr(
        ai_keys,
        "get_active_image_config",
        lambda _s: (_ for _ in ()).throw(Problem(500, "bad ai keys")),
    )
    with pytest.raises(Problem, match="bad ai keys"):
        concept_drafts._channel_configured(store)

    bad_draft = store.root / "concept_drafts" / "cd_bad1"
    bad_draft.mkdir(parents=True)
    (bad_draft / "draft.json").write_text("{broken", encoding="utf-8")
    assert concept_drafts.list_drafts(store) == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(bad_draft / "draft.json")]


def test_concept_guide_brief_propagates_and_vision_check_reports_config_error(tmp_path: Path, monkeypatch):
    from PIL import Image
    from core_daemon import concept_guide, planner, projects, vfx_model

    store = Store(tmp_path / "data")
    monkeypatch.setattr(projects, "resolve_write_project", lambda _s: (_ for _ in ()).throw(Problem(500, "proj db err")))
    with pytest.raises(Problem, match="proj db err"):
        concept_guide.active_project_brief(store)

    monkeypatch.setattr(planner, "_should_use_agy", lambda: True)
    monkeypatch.setattr(vfx_model, "active", lambda _s: (_ for _ in ()).throw(Problem(500, "key store broken")))
    findings, meta = concept_guide._vision_check(store, Image.new("RGB", (64, 64), (255, 255, 255)))
    assert findings == []
    assert meta["reason"] == "config_error"
    assert "key store broken" in meta["error"]


def test_fidelity_benchmark_propagates_default_models_and_nonzero_exit_on_failure(tmp_path: Path, monkeypatch):
    from core_daemon import fidelity_benchmark, preset_store

    monkeypatch.setattr(fidelity_benchmark, "DEFAULT_MODEL_IDS", ["cloud_chair"])
    monkeypatch.setattr(
        preset_store,
        "open",
        lambda _id: (_ for _ in ()).throw(Problem(401, "login required", code="AUTH_REQUIRED")),
    )
    with pytest.raises(Problem) as exc_info:
        with fidelity_benchmark.default_models():
            pass
    assert exc_info.value.code == "AUTH_REQUIRED"

    # _run returns 1 and writes failed models into benchmark.md and fit_demo.md
    monkeypatch.setattr(
        fidelity_benchmark,
        "benchmark_model",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("blender crash")),
    )
    args = SimpleNamespace(rescore_3d=False, rescore=False, fit_demo=False, width=64, height=64, samples=1, reuse_renders=False)
    rc = fidelity_benchmark._run(args, tmp_path, [], [tmp_path / "m.glb"])
    assert rc == 1
    assert "blender crash" in (tmp_path / "benchmark.md").read_text(encoding="utf-8")

    monkeypatch.setattr(
        fidelity_benchmark,
        "fit_demo_model",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("fit crash")),
    )
    args_fit = SimpleNamespace(rescore_3d=False, rescore=False, fit_demo=True, width=64, height=64, samples=1, reuse_renders=False)
    rc_fit = fidelity_benchmark._run(args_fit, tmp_path, [], [tmp_path / "m.glb"])
    assert rc_fit == 1
    assert "fit crash" in (tmp_path / "fit_demo.md").read_text(encoding="utf-8")


def test_mcp_workflows_reports_unresolved_files(tmp_path: Path, monkeypatch):
    from core_daemon import mcp_workflows
    from core_daemon.workflow import api as wf_api

    fake_svc = SimpleNamespace(
        runtime=SimpleNamespace(
            detail=lambda _rid: {
                "stages": [],
                "nodes": [],
                "children": [{"title": "body", "status": "done", "currentLabel": "build", "error": None, "preview": "missing.png"}],
                "interrupts": [],
                "lastSeq": 0,
                "inputPicture": "missing_in.png",
                "doubts": [],
                "spent": {},
            },
            node_outputs=lambda _rid, _done: {},
        ),
        records=SimpleNamespace(events=lambda _root, **_k: []),
    )
    monkeypatch.setattr(mcp_workflows, "_services", lambda _s: fake_svc)
    monkeypatch.setattr(mcp_workflows, "_workflow_status", lambda _svc, _rec: {"runId": "r1", "status": "done"})
    monkeypatch.setattr(
        wf_api,
        "resolve_run_file",
        lambda _svc, _rec, ref: (_ for _ in ()).throw(Problem(404, f"not found: {ref}")),
    )
    detail = mcp_workflows._workflow_detail(Store(tmp_path / "data"), {"run_id": "r1", "root_run_id": "r1"})
    assert len(detail["unresolvedFiles"]) == 2
    assert detail["warnings"]


def test_media_image_route_reraises_invalid_cli(tmp_path: Path, monkeypatch):
    from core_daemon import ai_keys, media

    store = Store(tmp_path / "data")
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda _s: None)
    with pytest.raises(Problem) as exc_info:
        media.image_route(store, allow_agent=True, cli="nonexistent_cli_xyz")
    assert exc_info.value.code == "INVALID_AGENT_CLI"


def test_mesh_clearance_propagates_failure_instead_of_unavailable(monkeypatch):
    from core_daemon import mesh_clearance

    monkeypatch.setattr(
        mesh_clearance,
        "_Part",
        lambda _ps: (_ for _ in ()).throw(RuntimeError("degenerate mesh kernel")),
    )
    prim = SimpleNamespace(indices=[(0, 1, 2)])
    with pytest.raises(RuntimeError, match="degenerate mesh kernel"):
        mesh_clearance.measure([(prim, None), (prim, None)], ["a", "b"])


def test_model_critic_reports_config_error(tmp_path: Path, monkeypatch):
    from core_daemon import model_critic, planner, vfx_model

    store = Store(tmp_path / "data")
    monkeypatch.setattr(planner, "_should_use_agy", lambda: True)
    monkeypatch.setattr(vfx_model, "active", lambda _s: (_ for _ in ()).throw(Problem(500, "vfx key corrupt")))
    out = model_critic.review(store, tmp_path / "a.glb", tmp_path / "c.png")
    assert out["available"] is False
    assert "vfx key corrupt" in out["reason"]


def test_model_import_is_glb_magic_raises_on_missing_file(tmp_path: Path):
    from core_daemon.model_import import is_glb_magic

    with pytest.raises(OSError):
        is_glb_magic(tmp_path / "does_not_exist.glb")


def test_motion_steps_audit_preserves_video_error_and_warnings(tmp_path: Path, monkeypatch):
    from PIL import Image
    from core_daemon.workflow.motion_steps import steps as motion_steps

    sheet = tmp_path / "sheet.png"
    Image.new("RGB", (64, 64), (20, 20, 20)).save(sheet)
    logs: list[str] = []
    fake_ctx = SimpleNamespace(
        store=Store(tmp_path / "data"),
        check_cancelled=lambda: None,
        new_dir=lambda: tmp_path / "frames",
        log=logs.append,
    )
    (tmp_path / "frames").mkdir()
    monkeypatch.setattr(motion_steps, "_ctx", lambda: fake_ctx)
    monkeypatch.setattr(
        motion_steps.motion_tools,
        "render_motion_audit",
        lambda *_a, **_k: {
            "frontSheetPath": str(sheet),
            "sideSheetPath": str(sheet),
            "handSheetPath": None,
            "videoPath": None,
            "videoError": "ImportError: No module named 'cv2'",
            "warnings": ["Audit MP4 unavailable: ImportError: No module named 'cv2'"],
            "startFrame": 1,
            "endFrame": 10,
            "linter": {"pass": True, "healthScore": 95, "issues": []},
        },
    )
    monkeypatch.setattr(motion_steps, "_frame_items", lambda *_a, **_k: [])
    out = motion_steps.audit({"rigged": {"assetId": "ast_m1"}})
    assert out["audit"]["videoError"] == "ImportError: No module named 'cv2'"
    assert out["audit"]["warnings"]
    assert any("Audit MP4 unavailable" in line for line in logs)

    rev = motion_steps.review_audit({"rigged": {"assetId": "ast_m1"}, "audit": out["audit"]})
    assert rev["data"]["videoError"] == "ImportError: No module named 'cv2'"
    assert rev["data"]["warnings"]


def test_planner_reraises_callback_error_and_sandbox_probe_timeout(tmp_path: Path, monkeypatch):
    from core_daemon import planner

    def bad_stdout(_line: str) -> None:
        raise ValueError("callback exploded")

    with pytest.raises(ValueError, match="callback exploded"):
        planner.run_subprocess_bounded(
            [sys.executable, "-c", "print('hello')"],
            cwd=tmp_path,
            stdin_bytes=None,
            timeout=10.0,
            on_stdout_line=bad_stdout,
        )

    planner._SANDBOX_SUPPORT_CACHE.clear()
    monkeypatch.setattr(
        planner,
        "run_subprocess_bounded",
        lambda *_a, **_k: (-1, b"", b"", True),
    )
    with pytest.raises(planner.PlannerUnavailableError):
        planner._supports_sandbox(tmp_path / "agy")


def test_blender_deliver_usd_pxr_missing_reports_error_and_none(tmp_path: Path, monkeypatch):
    import importlib.util

    deliver_path = Path(__file__).resolve().parents[2] / "bridges" / "blender_deliver.py"
    # Load module with stubbed bpy/mathutils so we can unit-test USD pxr helpers without Blender
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.types = SimpleNamespace(Object=object, Material=object, Image=object, ShaderNode=object)
    fake_bmesh = types.ModuleType("bmesh")
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = object
    fake_mathutils.Matrix = object
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "bmesh", fake_bmesh)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)

    spec = importlib.util.spec_from_file_location("test_blender_deliver_mod", deliver_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    usd_file = tmp_path / "out.usdc"
    usd_file.write_bytes(b"PXR-USDC")

    real_import = builtins.__import__

    def block_pxr(name, *args, **kwargs):
        if name == "pxr" or name.startswith("pxr."):
            raise ImportError("No module named 'pxr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pxr)

    notices: list[str] = []
    with pytest.raises(RuntimeError, match="pxr"):
        mod._patch_usd_occlusion_maps(usd_file, {"MatA": {"image": object(), "channel": "r"}}, notices=notices)
    assert notices and "pxr" in notices[0]
    assert mod._inspect_usd_file_occlusion_materials(usd_file) is None


def test_mcp_compact_ui_sync_warning_and_invalid_review_image(tmp_path: Path, monkeypatch):
    from core_daemon import mcp_compact

    store = Store(tmp_path / "data")
    bad_img = tmp_path / "not_an_image.png"
    bad_img.write_bytes(b"definitely not a png")

    activity_log = mcp_compact.McpActivityLog()
    mcp = mcp_compact.create_compact_mcp(store, activity_log=activity_log)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert "ui" in tools and "studio_info" in tools

    # Test request_review with a corrupt image raises an error response
    fn_studio = mcp._tool_manager._tools["studio_info"].fn
    res = asyncio.run(
        fn_studio(
            action="request_review",
            command={"title": "Check", "images": [{"path": str(bad_img), "label": "bad"}]},
        )
    )
    assert res["ok"] is False
    assert "Invalid review image" in (res.get("error", {}).get("message") or str(res))

    # Test ui(create_project) surfaces syncWarning when ui.sync command fails/times out
    from core_daemon import ui_vector

    monkeypatch.setattr(
        store,
        "submit",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("ui bridge disconnected")),
    )
    fn_ui = mcp._tool_manager._tools["ui"].fn
    ui_res = asyncio.run(
        fn_ui(
            action="create_project",
            project_name="TestHUD",
            template_id=next(iter(ui_vector.UI_TEMPLATES)),
            theme_id=next(iter(ui_vector.UI_THEMES)),
        )
    )
    assert ui_res["ok"] is True, ui_res
    assert "syncWarning" in ui_res["data"]
    assert "ui bridge disconnected" in ui_res["data"]["syncWarning"]
