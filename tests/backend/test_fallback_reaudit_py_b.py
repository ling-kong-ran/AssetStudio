"""Regression tests for strict fallback re-audit (py_b public modules)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from core_daemon import (
    single_review,
    skill_packages,
    skill_store,
    storage,
    store as store_mod,
    tripo_client,
    turnaround_draw,
    ui_engine,
    ui_vector,
    vfx_volume,
)
from core_daemon import damaged_files
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, registry, runtime
from core_daemon.workflow.channels import desktop_os, settings as channel_settings
from core_daemon.workflow.graphs import model_3d as model_3d_graph
from core_daemon.workflow.model3d import assemble, build as model3d_build, placement_fit, surface, visible_review
from core_daemon.workflow.records import Records
from core_daemon.workflow.vfx_steps import distinct


def _load_script(rel: str, name: str):
    path = Path(__file__).resolve().parents[2] / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_single_review_recent_reports_a_corrupt_job_and_opening_it_raises(tmp_path: Path) -> None:
    store = Store(tmp_path)
    bad_dir = store.exports / "single_assets" / ("sa_" + "a" * 20)
    bad_dir.mkdir(parents=True)
    (bad_dir / "job.json").write_text("{broken json", encoding="utf-8")
    assert single_review.recent(store) == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(bad_dir / "job.json")]
    with pytest.raises(json.JSONDecodeError):
        single_review._read(bad_dir)


def test_skill_packages_app_version_raises_on_corrupt_package_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASSET_STUDIO_APP_VERSION", raising=False)
    monkeypatch.setattr(skill_packages, "_CACHED_APP_VERSION", None)
    fake_pkg = tmp_path / "package.json"
    fake_pkg.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(skill_packages, "__file__", str(tmp_path / "core_daemon" / "skill_packages.py"))
    with pytest.raises(skill_packages.PackageError) as exc:
        skill_packages.app_version()
    assert exc.value.code == "INVALID_APP_VERSION"
    monkeypatch.setattr(skill_packages, "_CACHED_APP_VERSION", None)


def test_skill_store_rejects_corrupt_settings_keys_overrides_and_non_json_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)

    # Corrupt skill_settings.json must raise instead of resetting and overwriting
    settings_file = skill_store._settings_file(store)
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(Problem) as e_set:
        skill_store.read_settings(store)
    assert e_set.value.code == "SKILL_SETTINGS_CORRUPT"
    assert settings_file.read_text(encoding="utf-8") == "{corrupt"

    # Corrupt pinned keys file must raise
    keys_file = skill_store._pinned_keys_file(store)
    keys_file.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr("core_daemon.cloud_client._build_config", lambda: {})
    with pytest.raises(Problem) as e_keys:
        skill_store.pinned_skill_keys(store)
    assert e_keys.value.code == "SKILL_KEYS_CORRUPT"

    # Malformed offered key from cloud must raise
    keys_file.unlink()
    with pytest.raises(Problem) as e_pin:
        skill_store.pin_skill_keys(store, [{"kid": "k1", "publicKey": "not-valid-base64!!!"}])
    assert e_pin.value.code == "SKILL_KEYS_INVALID"

    # Corrupt override metadata must raise
    md_path, meta_path = skill_store._override_paths(store, "assetstudio-vfx", "SKILL")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("# override", encoding="utf-8")
    meta_path.write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        skill_store.get_override(store, "assetstudio-vfx", "SKILL")

    # Corrupt job.json in extract_job_evidence must raise instead of returning found=False
    sa_dir = store.exports / "single_assets" / ("sa_" + "b" * 20)
    sa_dir.mkdir(parents=True)
    (sa_dir / "job.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        skill_store.extract_job_evidence(store, "sa_" + "b" * 20)

    # Corrupt evidence_json in _row_to_lesson must raise
    with pytest.raises(ValueError):
        skill_store._row_to_lesson({"evidence_json": "{bad"}, "default")

    # Corrupt bundled_versions.json must raise
    fake_skills = tmp_path / "fake_bundled_skills"
    fake_skills.mkdir()
    (fake_skills / "bundled_versions.json").write_text("{bad", encoding="utf-8")
    monkeypatch.setattr("core_daemon.agent_skills.skills_root", lambda: fake_skills)
    with pytest.raises(ValueError):
        skill_store.bundled_skill_version("assetstudio-vfx")

    # has_running_job must propagate DB errors instead of returning False
    monkeypatch.setattr(store, "connect", lambda: (_ for _ in ()).throw(RuntimeError("db broken")))
    with pytest.raises(RuntimeError, match="db broken"):
        skill_store.has_running_job(store)

    # _public_cloud_get must raise 502 on non-JSON 200 response
    import httpx

    class _FakeResp:
        status_code = 200

        def json(self):
            raise ValueError("not json")

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url):
            return _FakeResp()

    monkeypatch.setattr("core_daemon.cloud_client.cloud_url", lambda: "https://cloud.example.test")
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    with pytest.raises(Problem) as e_http:
        skill_store._public_cloud_get("/cloud/skills/keys")
    assert e_http.value.code == "CLOUD_BAD_RESPONSE"


def test_storage_propagates_errors_and_reports_failed_cache_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)

    # list_active_tasks must propagate DB failure
    monkeypatch.setattr(store, "connect", lambda: (_ for _ in ()).throw(RuntimeError("sqlite locked")))
    with pytest.raises(RuntimeError, match="sqlite locked"):
        storage.list_active_tasks(store)

    # storage_info must propagate disk_usage OSError
    store2 = Store(tmp_path / "s2")
    with monkeypatch.context() as mp:
        mp.setattr(storage.shutil, "disk_usage", lambda p: (_ for _ in ()).throw(OSError("io error")))
        with pytest.raises(OSError, match="io error"):
            storage.storage_info(store2)

    # clear_caches must report errors and ok=False when unlink fails
    store3 = Store(tmp_path / "s3")
    cache_dir = store3.root / storage.ALWAYS_SAFE_CACHE_DIRS[0]
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / "locked.tmp"
    f.write_bytes(b"hello")
    orig_unlink = Path.unlink

    def _fail_unlink(self, *a, **kw):
        if self == f:
            raise PermissionError("file in use")
        return orig_unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", _fail_unlink)
    res = storage.clear_caches(store3)
    assert res["ok"] is False
    assert res.get("errors")
    assert storage.ALWAYS_SAFE_CACHE_DIRS[0] not in res["cleared"]


def test_store_rejects_corrupt_pointer_meta_json_and_reports_blob_reclaim_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "library.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable"):
        store_mod.read_pointer(cfg_dir)

    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "library.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        store_mod.record_previous_root(lib, tmp_path / "old")
    with pytest.raises(ValueError):
        Store(lib)

    # Corrupt JSON in _parse_* helpers must raise ValueError
    with pytest.raises(ValueError):
        store_mod._parse_tags("{bad")
    with pytest.raises(ValueError):
        store_mod._parse_origin_presets("{bad")
    with pytest.raises(ValueError):
        store_mod._parse_origin_versions("{bad")

    # delete_assets reports blob unlink OSError in warnings and does not inflate freedBytes
    store = Store(tmp_path / "oklib")
    glb = tmp_path / "sample.glb"
    meta = b'{"asset":{"version":"2.0"}} '
    glb.write_bytes(
        b"glTF"
        + (2).to_bytes(4, "little")
        + (20 + len(meta)).to_bytes(4, "little")
        + len(meta).to_bytes(4, "little")
        + b"JSON"
        + meta
    )
    rec = store.import_path(glb, name="sample.glb", source="local")
    blob = store.objects / (rec["sha256"] + ".glb")
    orig_unlink = Path.unlink

    def _fail_blob(self, *a, **kw):
        if self == blob:
            raise PermissionError("locked blob")
        return orig_unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", _fail_blob)
    del_res = store.delete_assets([rec["id"]])
    assert del_res["freedBytes"] == 0
    assert del_res.get("warnings")


def test_tripo_and_turnaround_propagate_key_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store(tmp_path)
    monkeypatch.setattr(
        "core_daemon.ai_keys.get_decrypted_key",
        lambda s, pid: (_ for _ in ()).throw(Problem(500, "cannot decrypt key")),
    )
    with pytest.raises(Problem, match="cannot decrypt"):
        tripo_client.resolve_settings(store)

    monkeypatch.setattr(
        "core_daemon.ai_keys.is_image_generation_configured",
        lambda s: (_ for _ in ()).throw(Problem(500, "corrupt ai_keys")),
    )
    with pytest.raises(Problem, match="corrupt ai_keys"):
        turnaround_draw.available(store)


def test_ui_engine_and_ui_vector_reject_invalid_color_and_corrupt_files(tmp_path: Path) -> None:
    with pytest.raises(Problem) as exc:
        ui_engine._rgba("not-a-real-color")
    assert exc.value.status == 422

    store = Store(tmp_path)
    idx_path = ui_vector._index_path(store)
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text("{bad index", encoding="utf-8")
    with pytest.raises(Problem) as e_idx:
        ui_vector.list_projects(store)
    assert e_idx.value.status == 500

    # A corrupt project is left out and reported; opening it raises
    idx_path.write_text(json.dumps({"activeProjectId": "p1", "order": ["p1"]}), encoding="utf-8")
    proj_path = ui_vector._project_path(store, "p1")
    proj_path.write_text("{corrupt project", encoding="utf-8")
    assert ui_vector.list_projects(store)["projects"] == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(proj_path)]
    with ui_vector._UI_LOCK, pytest.raises(ValueError):
        ui_vector._load_project_locked(store, "p1")


def test_vfx_volume_propagates_bad_catalog_unknown_problem_and_silent_bugs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Invalid catalog entry raises ValueError instead of silent drop
    monkeypatch.setattr("core_daemon.preset_store.signed_in", lambda: True)
    monkeypatch.setattr(
        "core_daemon.preset_store.catalog",
        lambda fam: [{"id": "vfx_volume.bad", "slug": "bad", "meta": {"size": -1}}],
    )
    with pytest.raises(ValueError):
        vfx_volume.delivered()

    # Unknown Problem code in library() must propagate instead of mapping to "offline"
    monkeypatch.setattr(
        vfx_volume,
        "delivered",
        lambda: {"custom": ({"asset": "vfx_volume.custom"}, {"i18n": {}})},
    )
    monkeypatch.setattr("core_daemon.preset_store.licence", lambda: None)
    monkeypatch.setattr(
        "core_daemon.preset_store.check",
        lambda aid: (_ for _ in ()).throw(Problem(502, "integrity broken", code="INTEGRITY_FAILED")),
    )
    with pytest.raises(Problem) as e_lib:
        vfx_volume.library()
    assert e_lib.value.code == "INTEGRITY_FAILED"

    # silent() must propagate non-availability exceptions from tracks()
    monkeypatch.setattr(vfx_volume, "active", lambda g: True)
    monkeypatch.setattr(vfx_volume, "tracks", lambda g, c: (_ for _ in ()).throw(ZeroDivisionError("boom")))
    with pytest.raises(ZeroDivisionError):
        vfx_volume.silent({"layers": []})


def test_desktop_os_pending_rejects_invalid_cursor() -> None:
    ch = desktop_os.DesktopOSChannel()
    with pytest.raises(Problem) as exc:
        ch.pending(after="not-an-int")
    assert exc.value.status == 422


def test_channel_settings_reports_unreadable_fernet_secret(tmp_path: Path) -> None:
    store = Store(tmp_path)
    recs = Records(store)
    recs.put_setting(
        channel_settings._CHANNELS_KEY,
        {
            "desktop": {"enabled": True, "delaySeconds": 30},
            "webhook": {
                "enabled": True,
                "url": "https://example.test/hook",
                "includePaths": False,
                "secretEntry": {"fernetKey": "corrupted-ciphertext"},
            },
        },
    )
    with pytest.raises(Problem) as exc:
        channel_settings.webhook_secret(recs)
    assert exc.value.code == "CHANNEL_SECRET_UNREADABLE"

    public = channel_settings.load_channels(recs)
    assert public["webhook"]["secretUnreadable"] is True
    assert public["webhook"]["secretError"]


def test_codex_model_raises_on_corrupt_config_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert model_3d_graph._codex_model() is None
    (tmp_path / "config.toml").write_text("model = [unclosed", encoding="utf-8")
    with pytest.raises(ValueError):
        model_3d_graph._codex_model()


def test_workflow_model3d_build_and_visible_review_and_placement_fit_and_surface_and_assemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # build.gather_facts propagates Problem from list_cli_capabilities
    store = Store(tmp_path)
    fake_ctx = SimpleNamespace(store=store, cancel=None, records=None, root_run_id="r1")
    monkeypatch.setattr(
        "core_daemon.agent_cli.list_cli_capabilities",
        lambda s: (_ for _ in ()).throw(Problem(500, "cli config corrupt")),
    )
    with pytest.raises(Problem, match="cli config corrupt"):
        model3d_build.gather_facts(fake_ctx, {})

    # visible_review.measure returns explicit unavailable dict on error
    state = {
        "conceptPath": str(tmp_path / "missing.png"),
        "assembly": {"owners": {"a": "a"}, "procedural": True, "triangles": 100, "glbPath": str(tmp_path / "m.glb")},
        "camera": {
            "target": [0, 0, 0],
            "distance": 2.0,
            "azimuthDeg": 0.0,
            "elevationDeg": 10.0,
            "image": {"aspect": [1, 1], "offset": [0.5, 0.5], "scale": 1.0},
        },
    }
    res = visible_review.measure(state, tmp_path / "lit.png")
    assert res.get("unavailable") is True
    assert res.get("reason")

    # surface.uv logs to ctx.log when input UV audit fails
    logs: list[str] = []
    uv_dir = tmp_path / "uv"
    uv_dir.mkdir()
    src_glb = tmp_path / "bad.glb"
    src_glb.write_bytes(b"not a glb")
    ctx = SimpleNamespace(new_dir=lambda: uv_dir, log=logs.append)
    token = gates.set_context(ctx)
    try:
        monkeypatch.setattr(surface, "_run_blender", lambda *a, **kw: "blender failed")
        out = surface.uv({"shape": {"glbPath": str(src_glb)}, "budget": {"category": "small_prop"}, "platform": "pc"})
    finally:
        gates.reset_context(token)
    assert out["unwrapped"]["error"] == "blender failed"
    assert any("input UV audit unavailable" in m for m in logs)

    # assemble.render records unreadable preview warning in paths and ctx.log
    logs2: list[str] = []
    rend_dir = tmp_path / "rend"
    rend_dir.mkdir()
    concept = tmp_path / "concept.png"
    from PIL import Image
    Image.new("RGB", (64, 64), (255, 255, 255)).save(concept)
    fake_frame = SimpleNamespace(rgba=__import__("numpy").full((16, 16, 4), 255, dtype="uint8"))

    class _FakeInspector:
        def __init__(self, *a, **kw):
            pass

        def frame(self, az, el, size=512):
            return fake_frame

    ctx2 = SimpleNamespace(new_dir=lambda: rend_dir, log=logs2.append, check_cancelled=lambda: None)
    token2 = gates.set_context(ctx2)
    try:
        monkeypatch.setattr("core_daemon.inspection_rays.Inspector", _FakeInspector)
        monkeypatch.setattr(
            "core_daemon.workflow.model3d.studio_light.estimate",
            lambda *a, **kw: (_ for _ in ()).throw(ValueError("no light hint")),
        )

        def _write_corrupt_lit(script, args, **kw):
            (rend_dir / "concept_lit.png").write_bytes(b"corrupt png bytes")

        monkeypatch.setattr("core_daemon.material_process._run_local_blender_script", _write_corrupt_lit)
        res_render = assemble.render(
            {
                "modulePlan": {"palette": {}},
                "assembly": {"glbPath": str(src_glb), "procedural": False},
                "conceptPath": str(concept),
                "camera": {"azimuthDeg": 30.0, "elevationDeg": 20.0, "target": [0, 0, 0]},
            }
        )
    finally:
        gates.reset_context(token2)
    assert any("standard studio lighting" in m for m in logs2)
    assert any("Unreadable concept preview" in m for m in logs2)
    assert "Unreadable concept preview" in res_render["renders"].get("lightingWarning", "")

    # placement_fit logs skipped combined trial via ctx.log
    logs3: list[str] = []
    ctx3 = SimpleNamespace(log=logs3.append, check_cancelled=lambda: None, new_dir=lambda: tmp_path)
    monkeypatch.setattr(placement_fit, "_bodies", lambda src: {})
    monkeypatch.setattr(placement_fit, "propose", lambda *a, **kw: {})
    monkeypatch.setattr(placement_fit, "_align_static", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad proj")))
    pf_res = placement_fit.resolve(
        {"assembly": {"glbPath": str(src_glb)}, "components": {}},
        {"clearanceStatus": "ready", "ok": True, "interfaceChecks": [], "joints": {"joints": [], "motionMargins": {"a": 1.0}}},
        ctx3,
    )
    assert pf_res == {}
    assert any("combined alignment trial skipped" in m for m in logs3)


def test_workflow_registry_and_runtime_error_reporting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # registry.load_builtin propagates broken graph import
    monkeypatch.setattr(
        registry.pkgutil,
        "iter_modules",
        lambda path: [SimpleNamespace(name="_broken_graph_mod")],
    )
    monkeypatch.setattr(
        registry.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError("broken graph")),
    )
    with pytest.raises(ImportError, match="broken graph"):
        registry.load_builtin()

    # runtime._iso_to_epoch raises on invalid ISO string
    with pytest.raises(ValueError):
        runtime._iso_to_epoch("not-a-timestamp")

    # runtime._bus emits log event when notification bus fails
    store = Store(tmp_path)
    rt = runtime.WorkflowRuntime(store)
    rt.records.create_run(
        run_id="r-bus", project_id="default", domain="model_3d", graph="main",
        title="t", status="running", root_run_id="r-bus", policy={}, input={}, locale="zh-CN",
        created_at=1.0, updated_at=1.0,
    )
    rt.bus = SimpleNamespace(finished=lambda *a: (_ for _ in ()).throw(RuntimeError("bus down")))
    rt._bus("finished", {"run_id": "r-bus"}, "done")
    evts = rt.events("r-bus")
    assert any(e["kind"] == "log" and "bus down" in e["payload"].get("text", "") for e in evts)

    # runtime._drain marks run failed if _run_job crashes outside its node
    rt.records.create_run(
        run_id="r-crash", project_id="default", domain="model_3d", graph="main",
        title="t", status="running", root_run_id="r-crash", policy={}, input={}, locale="zh-CN",
        created_at=1.0, updated_at=1.0,
    )
    rt._pending["r-crash"] = [runtime._Job({})]
    rt._active.add("r-crash")
    monkeypatch.setattr(rt, "_run_job", lambda rid, job: (_ for _ in ()).throw(RuntimeError("outer crash")))
    rt._drain("r-crash")
    run_after = rt.records.run("r-crash")
    assert run_after["status"] == "failed"
    assert "outer crash" in (run_after.get("error") or "")

    # runtime._autopilot emits log event when judge fails
    rt.records.create_run(
        run_id="r-auto", project_id="default", domain="model_3d", graph="main",
        title="t", status="waiting_human", root_run_id="r-auto", policy={}, input={}, locale="zh-CN",
        created_at=1.0, updated_at=1.0,
    )
    monkeypatch.setattr(
        registry,
        "get",
        lambda domain: SimpleNamespace(
            node=lambda nid: SimpleNamespace(judge=lambda st: (_ for _ in ()).throw(RuntimeError("judge exploded")))
        ),
    )
    monkeypatch.setattr(rt, "_graph", lambda d, g: SimpleNamespace(get_state=lambda cfg: SimpleNamespace(values={})))
    rt._autopilot({"run_id": "r-auto", "interrupt_id": "int-1", "node_id": "n1"})
    auto_evts = rt.events("r-auto")
    assert any(e["kind"] == "log" and "judge exploded" in e["payload"].get("text", "") for e in auto_evts)
    rt.close()


def test_vfx_distinct_captured_raises_on_corrupt_file(tmp_path: Path) -> None:
    assert distinct.captured(tmp_path / "missing.webp") is None
    corrupt = tmp_path / "corrupt.webp"
    corrupt.write_bytes(b"not a valid webp image")
    with pytest.raises(OSError):
        distinct.captured(corrupt)


def test_scripts_sync_write_config_and_agent_benchmark_propagate_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # sync_published_skills_for_build: non-network error fails with exit code 1 even without --require
    syncer = _load_script("scripts/sync_published_skills_for_build.py", "syncer_mod")
    monkeypatch.setattr(syncer, "sync_published_skills", lambda **kw: (_ for _ in ()).throw(ValueError("bad cfg")))
    with pytest.raises(ValueError, match="bad cfg"):
        syncer.main(["--config", str(tmp_path / "c.json"), "--out", str(tmp_path / "out")])
    monkeypatch.setattr(syncer, "sync_published_skills", lambda **kw: (_ for _ in ()).throw(URLError("offline")))
    assert syncer.main(["--config", str(tmp_path / "c.json"), "--out", str(tmp_path / "out")]) == 0

    # write_cloud_client_config: fetch_skill_keys raises on failure instead of returning None
    writer = _load_script("scripts/write_cloud_client_config.py", "writer_mod")
    monkeypatch.setattr(writer, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(URLError("unreachable")))
    with pytest.raises(URLError):
        writer.fetch_skill_keys("https://cloud.example.test")

    # agent_benchmark: store.asset_path failure propagates to failed row status instead of silent None
    bench = _load_script("scripts/agent_benchmark.py", "bench_mod")
    store = Store(tmp_path / "bench")
    monkeypatch.setattr("core_daemon.agent_model_jobs.capabilities", lambda s: {"available": True})
    monkeypatch.setattr(
        "core_daemon.agent_model_jobs.start_job",
        lambda *a, **kw: {"id": "j1", "stage": "completed", "assetId": "missing-id", "rounds": [{"passed": True}], "best": {"passed": True}},
    )
    monkeypatch.setattr(store, "asset_path", lambda aid: (_ for _ in ()).throw(Problem(404, "asset vanished")))
    row = bench.run_row_agent(
        store,
        {"id": "c1", "prompt": "box", "refSheet": str(tmp_path / "sheet.png"), "gtMeshNpz": str(tmp_path / "gt.npz")},
        "C",
        tmp_path / "out",
        cli="claude",
        mcp_port=8765,
        timeout_s=5.0,
    )
    assert row["status"] == "failed"
    assert "asset vanished" in row["reason"]
