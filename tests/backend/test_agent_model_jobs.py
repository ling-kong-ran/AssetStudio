"""Tests for M4: agent modeling jobs, local CLI launcher, MCP task protocol, and HTTP routes."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from core_daemon import agent_cli, agent_model_jobs
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_fixtures import box, chest, write_glb  # noqa: E402
from test_fidelity import _shape, _sheet, _views  # noqa: E402


def _b64_four_view_sheet(tmp_path: Path) -> str:
    p = _sheet(_views(_shape()), tmp_path / "sheet4.png")
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _b64_single_image() -> str:
    """Single centered shape on white background (only covers center / fails 4-view quadrant check)."""
    im = Image.new("RGB", (320, 320), (250, 250, 252))
    dr = ImageDraw.Draw(im)
    # Draw only inside the top-left quadrant so the other 3 quadrants are blank
    dr.rectangle([30, 30, 120, 120], fill=(80, 120, 180))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _write_fake_agent_script(path: Path, mode: str, store_root: Path, render_img: Path) -> Path:
    code = textwrap.dedent(
        f"""\
        import asyncio
        import json
        import re
        import sys
        import time
        from pathlib import Path

        sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
        from core_daemon.mcp_compact import create_compact_mcp
        from core_daemon.store import Store

        args = " ".join(sys.argv[1:])
        m = re.search(r"am_[a-f0-9]{{12}}", args)
        task_id = m.group(0) if m else ""
        print(f"FAKE_AGENT_START mode={mode!r} task_id={{task_id}}", flush=True)

        if {mode!r} == "crash":
            print("SIMULATED_CRASH_LINE_1", flush=True)
            print("SIMULATED_CRASH_LINE_2_TAIL", flush=True)
            sys.exit(2)

        if {mode!r} == "hang":
            print("FAKE_AGENT_SLEEPING", flush=True)
            time.sleep(30)
            sys.exit(0)

        from core_daemon import agent_model_jobs

        store = Store(Path({str(store_root)!r}))
        mcp = create_compact_mcp(store)
        sess_dir = store.root / "blender_sessions" / task_id
        asset = store.import_path(Path({str(chest(path.with_suffix(".glb")))!r}), source="test")

        async def run():
            tool = mcp._tool_manager.get_tool("model_3d")
            g = await tool.fn(action="task_get", params={{"task_id": task_id}})
            assert g["ok"], g
            # Stands in for the server scoring session renders (audit_diff -> _fidelity_for).
            agent_model_jobs.record_server_score(sess_dir, {{
                "isoScored": True,
                "overallScore": 93.4,
                "orthoGeometryScore": 94.2,
                "constructionViews": ["top", "side", "front"],
                "heldOutViews": ["iso"],
                "perView": {{"iso": {{"overall": 93.4, "role": "held_out"}}}},
            }})
            render = sess_dir / "captures_iso.png"
            render.write_bytes(Path({str(render_img)!r}).read_bytes())
            u = await tool.fn(
                action="task_update",
                params={{
                    "task_id": task_id,
                    "stage": "modeling",
                    "progress": 60,
                    "message": "第 1 轮评分完成",
                    "round": {{
                        "round": 1,
                        "fidelity": {{"isoScored": True, "perView": {{"iso": {{"overall": 1.0}}}}}},
                        "renders": {{"iso": str(render)}},
                        "note": "round 1 passed",
                    }},
                }},
            )
            assert u["ok"], u
            c = await tool.fn(
                action="task_complete",
                params={{"task_id": task_id, "asset_id": asset["id"]}},
            )
            assert c["ok"], c
            print("FAKE_AGENT_DONE", flush=True)

        asyncio.run(run())
        """
    )
    path.write_text(code, encoding="utf-8")
    return path


def test_fake_cli_completes_agent_modeling_job_and_cleans_mcp_config(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    sheet_p = _sheet(_views(_shape()), tmp_path / "ref_sheet.png")
    script = _write_fake_agent_script(tmp_path / "fake_ok.py", "ok", store.root, sheet_p)

    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None)

    orig_build = agent_model_jobs._build_cli_command

    def _patched_build(cli_name, cli_exe, instruction, job_dir, mcp_url, mcp_token):
        cmd, extra, cfg = orig_build(cli_name, cli_exe, instruction, job_dir, mcp_url, mcp_token)
        assert cfg is not None and cfg.is_file()
        return [sys.executable, str(script), instruction], extra, cfg

    monkeypatch.setattr(agent_model_jobs, "_build_cli_command", _patched_build)

    job = agent_model_jobs.start_job(
        store,
        ref_image_path=sheet_p,
        prompt="测试四视图建模",
        name="测试件",
        run_async=False,
    )
    assert job["stage"] == "completed", job
    assert job["assetId"]
    # The agent's own `fidelity` (iso 1.0) is ignored; the server score (93.4) is what counts.
    assert job["best"]["passed"] is True
    assert job["best"]["isoOverall"] == pytest.approx(93.4, abs=0.05)
    assert len(job["rounds"]) == 1
    assert "iso" in (job["rounds"][0].get("renderUrls") or {})
    # Temporary mcp_config.json must be cleaned up after exit
    assert not (store.root / "agent_model_jobs" / job["id"] / "mcp_config.json").exists()


def test_fake_cli_early_exit_marks_failed_with_log_tail(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    sheet_p = _sheet(_views(_shape()), tmp_path / "ref_sheet.png")
    script = _write_fake_agent_script(tmp_path / "fake_crash.py", "crash", store.root, sheet_p)

    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: sys.executable if name == "codex" else None)
    monkeypatch.setattr(
        agent_model_jobs,
        "_build_cli_command",
        lambda cli_name, cli_exe, instruction, job_dir, mcp_url, mcp_token: ([sys.executable, str(script), instruction], {}, None),
    )

    job = agent_model_jobs.start_job(store, ref_image_path=sheet_p, prompt="崩溃测试", run_async=False)
    assert job["stage"] == "failed"
    assert "agent 提前退出" in (job["error"] or "")
    assert "SIMULATED_CRASH_LINE_2_TAIL" in (job["error"] or "")


def test_single_image_and_text_only_return_needs_sheet_without_launching(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    launched = []
    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None)
    monkeypatch.setattr(agent_model_jobs, "launch", lambda *a, **kw: launched.append(True))

    app = create_app(store, "test-token")
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer test-token", "X-Studio-Client": "workspace"}

    # Text-only -> 422 NEEDS_SHEET
    r_text = client.post("/production/agent-model/start", json={"prompt": "一个金属零件"}, headers=hdrs)
    assert r_text.status_code == 422
    body_t = r_text.json()
    assert body_t.get("code") == "NEEDS_SHEET"
    assert body_t.get("inputKind") == "text"
    assert launched == []

    # Single-image (not a 4-view sheet) -> auto-routes into unified componentWorkflow without NEEDS_SHEET popup
    r_img = client.post(
        "/production/agent-model/start",
        json={"prompt": "单图测试", "imageBase64": _b64_single_image()},
        headers=hdrs,
    )
    assert r_img.status_code == 200
    body_i = r_img.json()
    assert body_i.get("ok") is True
    assert (body_i.get("job") or {}).get("componentWorkflow") is True


def _started_task(tmp_path: Path) -> tuple[Store, str, Path, str]:
    store = Store(tmp_path / "data")
    sheet_p = _sheet(_views(_shape()), tmp_path / "ref_sheet.png")
    tid = agent_model_jobs.task_start(store, ref_image_path=sheet_p, prompt="校验斜视评分")["taskId"]
    asset_id = store.import_path(chest(tmp_path / "model.glb"), source="test")["id"]
    return store, tid, store.root / "blender_sessions" / tid, asset_id


def test_task_complete_rejects_missing_iso_score(tmp_path: Path) -> None:
    store, tid, sess_dir, aid = _started_task(tmp_path)

    # 1. No rounds at all -> rejected
    with pytest.raises(Problem) as exc1:
        agent_model_jobs.task_complete(store, tid, asset_id=aid)
    assert exc1.value.status == 422

    # 2. Server score without a fitted iso camera -> rejected
    agent_model_jobs.record_server_score(
        sess_dir, {"isoScored": False, "overallScore": 95.0, "orthoGeometryScore": 95.0, "perView": {"top": {"overall": 95.0}}}
    )
    agent_model_jobs.task_update(store, tid, round_data={"round": 1})
    with pytest.raises(Problem) as exc2:
        agent_model_jobs.task_complete(store, tid, asset_id=aid)
    assert exc2.value.status == 422

    # 3. Server score WITH a held-out iso -> accepted, passed evaluated honestly
    agent_model_jobs.record_server_score(
        sess_dir,
        {"isoScored": True, "overallScore": 82.0, "orthoGeometryScore": 91.0,
         "constructionViews": ["top", "side", "front"], "perView": {"iso": {"overall": 82.0, "role": "held_out"}}},
    )
    agent_model_jobs.task_update(store, tid, round_data={"round": 2})
    done = agent_model_jobs.task_complete(store, tid, asset_id=aid)
    assert done["stage"] == "completed"
    assert done["best"]["passed"] is False  # 82.0 < 90.0 -> honestly recorded as not passed


def test_agent_supplied_fidelity_is_ignored(tmp_path: Path) -> None:
    store, tid, _sess_dir, aid = _started_task(tmp_path)
    forged = {"isoScored": True, "orthoGeometryScore": 99.0, "perView": {"iso": {"overall": 99.0, "role": "held_out"}}}
    job = agent_model_jobs.task_update(store, tid, round_data={"round": 1, "fidelity": forged})
    assert job["rounds"][0]["scored"] is False
    assert job["rounds"][0]["fidelity"] == {}
    assert job["best"]["passed"] is False
    with pytest.raises(Problem) as exc:
        agent_model_jobs.task_complete(store, tid, asset_id=aid)
    assert exc.value.status == 422


def test_task_update_cannot_set_terminal_stage_or_touch_finished_task(tmp_path: Path) -> None:
    store, tid, _sess_dir, _aid = _started_task(tmp_path)
    for st in ("completed", "failed", "cancelled"):
        with pytest.raises(Problem) as exc:
            agent_model_jobs.task_update(store, tid, stage=st)
        assert exc.value.status == 422
    assert agent_model_jobs.get_job(store, tid)["stage"] != "completed"

    agent_model_jobs.task_fail(store, tid, reason="测试失败")
    with pytest.raises(Problem) as exc2:
        agent_model_jobs.task_update(store, tid, stage="modeling")
    assert exc2.value.status == 409
    with pytest.raises(Problem) as exc3:
        agent_model_jobs.task_complete(store, tid, asset_id="anything")
    assert exc3.value.status == 409


def test_iso_used_for_construction_cannot_pass(tmp_path: Path) -> None:
    store, tid, sess_dir, aid = _started_task(tmp_path)
    agent_model_jobs.record_server_score(
        sess_dir,
        {"isoScored": True, "orthoGeometryScore": 96.0, "constructionViews": ["top", "side", "front", "iso"],
         "perView": {"iso": {"overall": 97.0, "role": "construction"}}},
    )
    job = agent_model_jobs.task_update(store, tid, round_data={"round": 1})
    assert job["best"]["passed"] is False
    with pytest.raises(Problem) as exc:
        agent_model_jobs.task_complete(store, tid, asset_id=aid)
    assert exc.value.status == 422


def test_task_complete_requires_existing_asset(tmp_path: Path) -> None:
    store, tid, sess_dir, _aid = _started_task(tmp_path)
    agent_model_jobs.record_server_score(
        sess_dir,
        {"isoScored": True, "orthoGeometryScore": 95.0, "constructionViews": ["top", "side", "front"],
         "perView": {"iso": {"overall": 95.0, "role": "held_out"}}},
    )
    agent_model_jobs.task_update(store, tid, round_data={"round": 1})
    with pytest.raises(Problem) as exc:
        agent_model_jobs.task_complete(store, tid, asset_id="does-not-exist")
    assert exc.value.status == 404


def test_renders_outside_session_are_rejected(tmp_path: Path) -> None:
    store, tid, _sess_dir, _aid = _started_task(tmp_path)
    outside = tmp_path / "elsewhere.png"
    Image.new("RGB", (8, 8)).save(outside)
    with pytest.raises(Problem) as exc:
        agent_model_jobs.task_update(store, tid, round_data={"round": 1, "renders": {"iso": str(outside)}})
    assert exc.value.status == 422


def test_delete_running_job_terminates_subprocess(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    sheet_p = _sheet(_views(_shape()), tmp_path / "ref_sheet.png")
    script = _write_fake_agent_script(tmp_path / "fake_hang.py", "hang", store.root, sheet_p)

    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None)
    monkeypatch.setattr(
        agent_model_jobs,
        "_build_cli_command",
        lambda cli_name, cli_exe, instruction, job_dir, mcp_url, mcp_token: ([sys.executable, str(script), instruction], {}, None),
    )

    job = agent_model_jobs.start_job(store, ref_image_path=sheet_p, prompt="运行中删除测试", run_async=True)
    jid = job["id"]

    # Wait until subprocess PID is registered
    proc = None
    for _ in range(60):
        with agent_model_jobs._STATE_LOCK:
            proc = agent_model_jobs._ACTIVE_PROCS.get(jid)
        if proc is not None:
            break
        time.sleep(0.05)
    assert proc is not None and proc.poll() is None

    res = agent_model_jobs.delete_job(store, jid)
    assert res["ok"] is True
    assert proc.poll() is not None  # subprocess was terminated
    assert not (store.root / "agent_model_jobs" / jid).exists()
    assert not list(store.stage.glob("deleted_job_*"))


@pytest.mark.parametrize("kind", ["agent job", "single asset"])
def test_a_job_whose_files_are_in_use_is_reported_and_stays_whole(tmp_path: Path, monkeypatch, kind: str) -> None:
    store = Store(tmp_path / "data")
    if kind == "agent job":
        jid, folder = "am_0123456789ab", store.root / "agent_model_jobs" / "am_0123456789ab"
    else:
        jid = "sa_" + "0" * 20
        folder = agent_model_jobs._single_assets_root(store) / jid
    folder.mkdir(parents=True)
    (folder / "job.json").write_text("{}", encoding="utf-8")
    (folder / "agent.log").write_text("still written to", encoding="utf-8")
    real = os.replace

    def busy(src, dst):
        if Path(src) == folder:
            raise PermissionError(13, "in use", str(src))
        real(src, dst)

    monkeypatch.setattr(agent_model_jobs.os, "replace", busy)
    monkeypatch.setitem(agent_model_jobs._delete_job_dir.__kwdefaults__, "wait_s", 0)
    with pytest.raises(Problem) as refused:
        agent_model_jobs.delete_job(store, jid)
    assert refused.value.status == 409 and refused.value.code == "JOB_FILES_IN_USE"
    assert sorted(p.name for p in folder.iterdir()) == ["agent.log", "job.json"]
    assert not list(store.stage.glob("deleted_job_*"))

    monkeypatch.setattr(agent_model_jobs.os, "replace", real)
    assert agent_model_jobs.delete_job(store, jid)["deleted"] == jid and not folder.exists()


def test_capabilities_and_settings_routes(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: None)
    app = create_app(store, "test-token")
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer test-token", "X-Studio-Client": "workspace"}

    caps = client.get("/production/agent-model/capabilities", headers=hdrs).json()
    assert caps["ok"] is True
    assert caps["available"] is False
    assert caps["imageGeneration"]["configured"] is False

    upd = client.put("/production/agent-model/settings", json={"preferredCli": "codex", "timeoutMinutes": 45}, headers=hdrs)
    assert upd.status_code == 200
    assert upd.json()["preferredCli"] == "codex"
    assert upd.json()["timeoutMinutes"] == 45


def test_agent_env_keeps_only_the_launched_cli_key(monkeypatch) -> None:
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "TRIPO_API_KEY"):
        monkeypatch.setenv(k, f"test-{k}")
    env_claude = agent_model_jobs._build_isolated_agent_env(cli_name="claude")
    assert env_claude.get("ANTHROPIC_API_KEY") == "test-ANTHROPIC_API_KEY"
    assert "OPENAI_API_KEY" not in env_claude and "TRIPO_API_KEY" not in env_claude
    env_codex = agent_model_jobs._build_isolated_agent_env(cli_name="codex")
    assert env_codex.get("OPENAI_API_KEY") == "test-OPENAI_API_KEY"
    assert "ANTHROPIC_API_KEY" not in env_codex and "TRIPO_API_KEY" not in env_codex


def test_single_image_task_omits_bogus_four_view_ceiling_and_reconciles_stale_agent(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    img_p = tmp_path / "concept.png"
    Image.new("RGB", (512, 512), (40, 80, 130)).save(img_p)

    started = agent_model_jobs.task_start(store, ref_image_path=img_p, name="Fortress", component_workflow=True)
    job = started["job"]
    assert job["input"]["kind"] == "image"
    assert job["referenceCheck"]["available"] is False
    assert job["referenceCheck"]["geometryCeiling"] is None
    assert job["hasLog"] is False

    # Simulate an abandoned external MCP task older than timeout -> reconciled to failed.
    raw = agent_model_jobs._read_raw(store, job["id"])
    assert raw is not None
    raw["updatedAt"] = time.time() - 7200
    (agent_model_jobs._job_dir(store, job["id"]) / "job.json").write_text(json.dumps(raw), encoding="utf-8")

    refreshed = agent_model_jobs.get_job(store, job["id"])
    assert refreshed["stage"] == "failed"
    assert refreshed["error"]


def test_list_jobs_surfaces_single_asset_jobs_and_media(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    sa_id = "sa_0123456789abcdef0123"
    sa_dir = store.exports / "single_assets" / sa_id
    (sa_dir / "v1").mkdir(parents=True)
    (sa_dir / "views").mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(sa_dir / "concept.png")
    Image.new("RGB", (64, 64), (50, 90, 120)).save(sa_dir / "v1" / "check.jpg")
    Image.new("RGB", (64, 64), (70, 110, 140)).save(sa_dir / "views" / "rulers.png")
    (sa_dir / "job.json").write_text(
        json.dumps({
            "id": sa_id,
            "name": "FrostBastion",
            "stage": "completed",
            "createdAt": time.time(),
            "revisions": [
                {
                    "revision": 1,
                    "sourceAsset": "glb-demo",
                    "check": {
                        "triangles": 12000,
                        "turnaround": {
                            "ready": True,
                            "meanMatch": 93.5,
                            "views": {"front": {"match": 92.0}, "top": {"match": 95.0}},
                        },
                    },
                }
            ],
            "delivery": {"asset": {"id": "glb-demo"}, "path": str(sa_dir / "lod0.glb"), "lods": [{"triangles": 12000}]},
        }),
        encoding="utf-8",
    )

    jobs = agent_model_jobs.list_jobs(store)
    found = next(j for j in jobs if j["id"] == sa_id)
    assert found["stage"] == "completed"
    assert found["assetId"] == "glb-demo"
    assert found["hasLog"] is False
    assert found["referenceCheck"]["available"] is False
    assert found["rounds"][0]["renderUrls"]["check"].endswith("v1__check.jpg")
    assert found["rounds"][0]["renderUrls"]["rulers"].endswith("views__rulers.png")
    assert agent_model_jobs.get_media_path(store, sa_id, "v1__check.jpg").is_file()
    assert agent_model_jobs.delete_job(store, sa_id)["deleted"] == sa_id
    assert not sa_dir.exists()


def test_mainstream_clis_detection_and_command_builders(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    monkeypatch.setattr(
        agent_model_jobs,
        "_which_cli",
        lambda name: f"/bin/{name}" if name in ("agy", "claude", "gemini", "cursor-agent", "opencode", "qwen", "copilot") else None,
    )
    caps = agent_model_jobs.capabilities(store)
    assert caps["available"] is True
    assert caps["activeCli"] == "antigravity"
    assert caps["activeCliLabel"] == "Antigravity CLI"
    for cid in ("antigravity", "claude", "gemini", "cursor", "opencode", "qwen", "copilot"):
        assert caps["clis"][cid]["installed"] is True

    # Unknown CLI aliases (such as legacy "agy") are rejected; callers must use canonical IDs.
    with pytest.raises(Problem) as alias_save_err:
        agent_model_jobs.save_cli_settings(store, preferred_cli="agy")
    assert alias_save_err.value.status == 422
    with pytest.raises(Problem) as alias_res_err:
        agent_model_jobs.resolve_cli(store, "agy")
    assert alias_res_err.value.status == 422

    saved = agent_model_jobs.save_cli_settings(store, preferred_cli="antigravity")
    assert saved["preferredCli"] == "antigravity"
    cli_name, cli_exe = agent_model_jobs.resolve_cli(store, "antigravity")
    assert cli_name == "antigravity"
    assert cli_exe.endswith("agy")

    # Verify Antigravity CLI writes `.agents/mcp_config.json` using `serverUrl`
    jd = tmp_path / "job_agy"
    jd.mkdir()
    cmd, extra, cfg = agent_model_jobs._build_cli_command(
        "antigravity", cli_exe, "build castle", jd, "http://127.0.0.1:4178/mcp", "tok-123"
    )
    assert cfg is not None and cfg.name == "mcp_config.json" and cfg.parent.name == ".agents"
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["mcpServers"]["assetstudio"]["serverUrl"] == "http://127.0.0.1:4178/mcp"
    assert data["mcpServers"]["assetstudio"]["headers"]["Authorization"] == "Bearer tok-123"
    assert "-p" in cmd and any("build castle" in arg for arg in cmd) and "--dangerously-skip-permissions" not in cmd
    assert extra["ASSETSTUDIO_MCP_URL"] == "http://127.0.0.1:4178/mcp"

    # Verify all other mainstream builders produce valid command & config
    for cid in ("gemini", "cursor", "opencode", "qwen", "copilot"):
        sub_dir = tmp_path / f"job_{cid}"
        sub_dir.mkdir()
        c_cmd, _c_env, c_cfg = agent_model_jobs._build_cli_command(
            cid, f"/bin/{cid}", "build prop", sub_dir, "http://127.0.0.1:4178/mcp", "tok-xyz"
        )
        assert any("build prop" in arg for arg in c_cmd)
        assert c_cfg is not None and c_cfg.is_file()


def test_custom_cli_settings_and_execution(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: None)

    # Enabling custom without command -> rejected
    with pytest.raises(Problem) as exc_empty:
        agent_model_jobs.save_cli_settings(store, preferred_cli="custom")
    assert exc_empty.value.status == 422

    # Unclosed quotes in args -> rejected
    with pytest.raises(Problem) as exc_bad_args:
        agent_model_jobs.save_cli_settings(store, custom_cli_command=sys.executable, custom_cli_args='--prompt "unclosed')
    assert exc_bad_args.value.status == 422

    # Save valid custom CLI using current python executable
    saved = agent_model_jobs.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="My Custom Agent",
        custom_cli_command=sys.executable,
        custom_cli_args='-c "import sys; print(sys.argv)" --cfg {mcp_config} --url {mcp_url} --prompt {prompt}',
    )
    assert saved["preferredCli"] == "custom"
    caps = agent_model_jobs.capabilities(store)
    assert caps["available"] is True
    assert caps["activeCli"] == "custom"
    assert caps["activeCliLabel"] == "My Custom Agent"
    assert caps["clis"]["custom"]["installed"] is True

    jd = tmp_path / "job_custom"
    jd.mkdir()
    cmd, extra, cfg = agent_model_jobs._build_cli_command(
        "custom",
        sys.executable,
        "build lantern",
        jd,
        "http://127.0.0.1:4178/mcp",
        "tok-custom",
        custom_cli=saved,
    )
    assert cfg is not None and cfg.is_file()
    assert str(cfg) in cmd
    assert "http://127.0.0.1:4178/mcp" in cmd
    assert any(arg.endswith("build lantern") for arg in cmd)
    assert extra["ASSETSTUDIO_MCP_TOKEN"] == "tok-custom"
    assert Path(extra["ASSETSTUDIO_PROMPT_FILE"]).read_text(encoding="utf-8") == f"{agent_cli.UNTRUSTED_CONTENT_NOTICE}\n\nbuild lantern"


def test_unified_agent_cli_powers_planner_and_global_assistant(tmp_path: Path, monkeypatch) -> None:
    from core_daemon import agent_cli, planner, studio_agent

    store = Store(tmp_path / "data")
    # Configure a custom CLI script that returns valid JSON in print mode and stream-json in MCP mode
    fake_cli = tmp_path / "fake_universal_cli.py"
    fake_cli.write_text(
        textwrap.dedent(
            """\
            import json, os, sys
            args = " ".join(sys.argv[1:])
            if os.environ.get("ASSETSTUDIO_MCP_URL"):
                print(json.dumps({"event": "tool_call", "tool": "vfx", "ok": True}))
                print(json.dumps({"event": "result", "response": "已通过全局 MCP 完成特效与动作编排"}))
            else:
                print('{"name": "cli_jump", "fps": 30, "duration": 1.0, "poses": [{"time": 0.0, "root": [0,0,0], "rotations": {"Hips": [0,0,0]}}, {"time": 1.0, "root": [0,0.4,0], "rotations": {"Hips": [0,0,0]}}]}')
            """
        ),
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="UniversalCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_cli}" --prompt {{prompt}}',
    )

    # 1. Planner (motion / VFX / critic) routes through the unified agent_cli using user's selected CLI
    plan = planner._invoke_agy_json("plan a jump", store=store, timeout=15.0)
    assert plan["name"] == "cli_jump"

    # 2. Global AI Assistant (`studio_agent.run_studio_agent`) routes to local CLI + MCP when reachable
    monkeypatch.setattr(agent_cli, "is_local_mcp_reachable", lambda mcp_port=None, timeout=0.25: True)
    res = studio_agent.run_studio_agent(
        store,
        message="帮我添加一个火焰特效并生成跳跃动作",
        context={"workspaceSummary": {"tab": "vfx", "frame": 0, "items": []}},
        mcp_port=4178,
    )
    assert res["ok"] is True
    assert res["mode"] == "local_cli"
    assert res["provider"]["name"] == "UniversalCLI"
    assert "全局 MCP" in res["reply"]
    assert res["toolLogs"] and res["toolLogs"][0]["tool"] == "vfx"


def test_studio_agent_requires_config_and_explicit_tool_arguments(tmp_path: Path, monkeypatch) -> None:
    from core_daemon import agent_cli, ai_keys, studio_agent

    store = Store(tmp_path / "data")
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "recipe")
    monkeypatch.setattr(ai_keys, "get_active_llm_config", lambda *a, **k: None)
    monkeypatch.setattr(agent_cli, "list_cli_capabilities", lambda *a, **k: {"available": False})

    # No provider/CLI configured -> AGENT_NOT_CONFIGURED (no local_fallback).
    assert not hasattr(studio_agent, "_run_local_copilot_fallback")
    assert not hasattr(studio_agent, "_COLOR_WORDS")
    with pytest.raises(Problem) as err:
        studio_agent.run_studio_agent(store, message="添加特效")
    assert err.value.code == "AGENT_NOT_CONFIGURED"

    # update_vfx_item / set_vfx_layer must NOT fall back to items[0] when id and selectedItemId are absent.
    ctx_with_item = {"workspaceSummary": {"items": [{"id": "fx-first"}], "selectedItemId": None}}
    commands, logs = [], []
    upd = studio_agent._exec_tool(store, "update_vfx_item", {"scale": 2.0}, ctx_with_item, commands, logs)
    assert upd["ok"] is False and not commands
    tune = studio_agent._exec_tool(
        store,
        "set_vfx_layer",
        {"layerId": "glow", "field": "opacity", "value": "0.5"},
        ctx_with_item,
        commands,
        logs,
    )
    assert tune["ok"] is False and not commands
    selected = {"workspaceSummary": {"selectedItemId": "fx-first"}}
    broken = studio_agent._exec_tool(store, "set_vfx_layer", {"layerId": "glow", "field": "opacity", "value": "half"}, selected, commands, logs)
    assert broken["ok"] is False and not commands
    studio_agent._exec_tool(store, "set_vfx_layer", {"layerId": "glow", "field": "motion.gravity", "value": "[0, -9.8, 0]"}, selected, commands, logs)
    assert commands.pop() == {"type": "vfx.layer.set", "id": "fx-first", "layerId": "glow", "field": "motion.gravity", "value": [0, -9.8, 0]}

    # add_scene_actor requires an explicit valid role.
    bad_actor = studio_agent._exec_tool(store, "add_scene_actor", {"assetId": "a1"}, {}, commands, logs)
    assert bad_actor["ok"] is False and not commands
    good_actor = studio_agent._exec_tool(store, "add_scene_actor", {"assetId": "a1", "role": "prop"}, {}, commands, logs)
    assert good_actor["ok"] is True and commands[-1]["actor"]["role"] == "prop"

    # generate_sfx requires explicit soundClass, material, and weight.
    bad_sfx = studio_agent._exec_tool(store, "generate_sfx", {"prompt": "heavy step"}, {}, commands, logs)
    assert bad_sfx["ok"] is False
    good_sfx = studio_agent._exec_tool(
        store,
        "generate_sfx",
        {"prompt": "step", "soundClass": "footstep", "material": "stone", "weight": "heavy"},
        {},
        commands,
        logs,
    )
    assert good_sfx["ok"] is True and good_sfx["audio"]["id"]

    # Unparseable tool-call JSON in OpenAI loop returns a tool error result instead of running with {}.
    replies = iter([
        {"choices": [{"message": {"role": "assistant", "tool_calls": [
            {"id": "tc-1", "type": "function", "function": {"name": "add_scene_actor", "arguments": "{broken json"}}
        ]}}]},
        {"choices": [{"message": {"role": "assistant", "content": "noted"}}]},
    ])
    captured_payloads: list[dict] = []

    def fake_post(url, headers, payload):
        captured_payloads.append(json.loads(json.dumps(payload)))
        return next(replies)

    monkeypatch.setattr(studio_agent, "_http_post_json", fake_post)
    loop_cmds, loop_logs = [], []
    reply = studio_agent._run_openai_loop(
        store,
        {"baseUrl": "http://127.0.0.1:9999", "apiKey": "k", "model": "m"},
        "place actor",
        [],
        {},
        loop_cmds,
        loop_logs,
    )
    assert reply == "noted" and not loop_cmds
    assert loop_logs and loop_logs[0]["ok"] is False and "Invalid JSON" in loop_logs[0]["summary"]
    tool_msg = [m for m in captured_payloads[1]["messages"] if m.get("role") == "tool"][0]
    assert json.loads(tool_msg["content"])["ok"] is False

    # _system_prompt and list_catalog propagate model_library errors instead of swallowing them.
    from core_daemon import model_library

    monkeypatch.setattr(model_library, "list_model_presets", lambda: (_ for _ in ()).throw(RuntimeError("catalog down")))
    with pytest.raises(RuntimeError, match="catalog down"):
        studio_agent._system_prompt(store, {})
    cat_err = studio_agent._exec_tool(store, "list_catalog", {"scope": "models"}, {}, [], [])
    assert cat_err["ok"] is False and "catalog down" in cat_err["error"]
    bad_scope = studio_agent._exec_tool(store, "list_catalog", {"scope": "unknown"}, {}, [], [])
    assert bad_scope["ok"] is False

    # scene_control rejects unknown action, missing frame/name, and invalid tab instead of substituting defaults.
    for bad_args in (
        {"action": "bogus"},
        {"action": "seek"},
        {"action": "switch_tab", "tab": "bogus"},
        {"action": "rename_scene", "name": "   "},
    ):
        res = studio_agent._exec_tool(store, "scene_control", bad_args, {}, [], [])
        assert res["ok"] is False

    # Empty LLM choices/candidates raise Problem(502) instead of silently returning success.
    monkeypatch.setattr(model_library, "list_model_presets", lambda: [])
    monkeypatch.setattr(studio_agent, "_http_post_json", lambda *_a, **_kw: {"choices": []})
    with pytest.raises(Problem) as exc_oai:
        studio_agent._run_openai_loop(store, {"baseUrl": "http://127.0.0.1:9999", "apiKey": "k", "model": "m"}, "hi", [], {}, [], [])
    assert exc_oai.value.status == 502
    monkeypatch.setattr(studio_agent, "_http_post_json", lambda *_a, **_kw: {"candidates": []})
    with pytest.raises(Problem) as exc_gem:
        studio_agent._run_gemini_loop(store, {"baseUrl": "http://127.0.0.1:9999", "apiKey": "k", "model": "m"}, "hi", [], {}, [], [])
    assert exc_gem.value.status == 502


def test_mcp_tool_scope_filtering_and_dispatch_guard(tmp_path: Path) -> None:
    from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp

    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)

    async def _check():
        # The default scope includes all workshop tools.
        all_tools = {t.name for t in await mcp.list_tools()}
        assert {"studio_info", "assets", "model_3d", "motion", "vfx", "sfx", "scene", "ui"}.issubset(all_tools)

        # The 3D scope also registers the desktop provider bridge. Shared media requires a live workshop turn.
        tok = MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "model_3d"})
        try:
            scoped_tools = {t.name for t in await mcp.list_tools()}
            assert scoped_tools == {"model_3d", "assets", "studio_info", "provider_browser"}
            assert "studio_media" not in scoped_tools
            sfx_tool = mcp._tool_manager.get_tool("sfx")
            blocked = await sfx_tool.fn(action="list_library")
            assert blocked["ok"] is False
            assert blocked["error"]["code"] == "TOOL_OUT_OF_SCOPE"
        finally:
            MCP_CLIENT_INFO.reset(tok)

    asyncio.run(_check())


def test_global_assistant_session_persistence_and_reset(tmp_path: Path) -> None:
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    fake_cli = tmp_path / "fake_session_cli.py"
    fake_cli.write_text(
        textwrap.dedent(
            """\
            import json, os, sys
            from pathlib import Path
            marker = Path.cwd() / "turn_count.txt"
            n = int(marker.read_text()) + 1 if marker.exists() else 1
            marker.write_text(str(n))
            print(json.dumps({"event": "result", "conversation_id": "conv_abc123", "response": f"turn={n} scope={os.environ.get('ASSETSTUDIO_MCP_SCOPE', '')}"}))
            """
        ),
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="SessionCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_cli}" --prompt {{prompt}}',
    )

    r1 = agent_cli.run_mcp_turn(store, "第一轮", scope="all", session_id="sid_test_1")
    r2 = agent_cli.run_mcp_turn(store, "第二轮", scope="all", session_id="sid_test_1")
    assert "turn=1" in r1["reply"]
    assert "turn=2" in r2["reply"]
    assert r2["resumed"] is True

    # Reset clears session & directory; next turn starts fresh at turn=1
    assert agent_cli.reset_session("sid_test_1") is True
    r3 = agent_cli.run_mcp_turn(store, "清空后第一轮", scope="all", session_id="sid_test_1")
    assert "turn=1" in r3["reply"]
    assert r3["resumed"] is False
    agent_cli.reset_session("sid_test_1")


def test_viewport_local_refine_uses_model_3d_scope_and_returns_new_asset(tmp_path: Path) -> None:
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    orig = store.import_path(chest(tmp_path / "model.glb"), source="test", name="Base")

    fake_refiner = tmp_path / "fake_refiner.py"
    fake_refiner.write_text(
        textwrap.dedent(
            f"""\
            import json, os, sys
            from pathlib import Path
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from core_daemon.store import Store

            # Verify scope is strictly model_3d and snip PNG was materialized
            assert os.environ.get("ASSETSTUDIO_MCP_SCOPE") == "model_3d", os.environ.get("ASSETSTUDIO_MCP_SCOPE")
            assert (Path.cwd() / "snip_1.png").is_file()
            s = Store(Path({str(store.root)!r}))
            updated = s.import_path(Path({str(chest(tmp_path / "refined.glb", extra=True))!r}), source="mcp", name="Base_refined")
            print(json.dumps({{"event": "result", "response": f"已修改并入库 {{updated['id']}}"}}))
            """
        ),
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="RefineCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_refiner}" --prompt {{prompt}}',
    )

    res = agent_model_jobs.refine_model_with_cli(
        store,
        asset_id=orig["id"],
        instruction="加粗炮管",
        parts=["Barrel"],
        snips=[{"label": "红圈1", "imageDataUrl": _b64_single_image()}],
        mcp_port=4178,
    )
    assert res["ok"] is True
    assert res["createdNewAsset"] is True
    assert res["assetId"] != orig["id"]
    assert "已修改" in res["reply"]

    # Unified flow also supports creating a brand-new model when no asset is currently loaded (asset_id=None)
    fake_creator = tmp_path / "fake_creator.py"
    fake_creator.write_text(
        textwrap.dedent(
            f"""\
            import json, os, sys
            from pathlib import Path
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from core_daemon.store import Store

            assert os.environ.get("ASSETSTUDIO_MCP_SCOPE") == "model_3d"
            s = Store(Path({str(store.root)!r}))
            created = s.import_path(Path({str(write_glb(tmp_path / "new.glb", {"Block": (box((0, 0, 0), (1, 1, 1)), (0, 0, 0))}))!r}), source="mcp", name="NewModel")
            print(json.dumps({{"event": "result", "response": f"已新建模型 {{created['id']}}"}}))
            """
        ),
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="CreatorCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_creator}" --prompt {{prompt}}',
    )
    res_new = agent_model_jobs.refine_model_with_cli(
        store,
        asset_id=None,
        instruction="新建一个石拱门",
        mcp_port=4178,
    )
    assert res_new["ok"] is True
    assert res_new["createdNewAsset"] is True
    assert res_new["assetId"] is not None
    assert "已新建模型" in res_new["reply"]


def test_live_turn_streams_events_and_supports_cancel(tmp_path: Path) -> None:
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    fake_stream_cli = tmp_path / "fake_stream_cli.py"
    fake_stream_cli.write_text(
        textwrap.dedent(
            f"""\
            import json, os, sys, time
            from pathlib import Path
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from core_daemon.store import Store

            print(json.dumps({{"event": "thought", "text": "分析用户指令并准备建模"}}), flush=True)
            print(json.dumps({{"event": "tool_call", "tool": "model_3d", "arguments": {{"action": "blender_build"}}}}), flush=True)
            time.sleep(0.15)
            s = Store(Path({str(store.root)!r}))
            created = s.import_path(Path({str(chest(tmp_path / "model.glb"))!r}), source="mcp", name="LiveModel")
            print(json.dumps({{"event": "tool_result", "tool": "model_3d", "ok": True}}), flush=True)
            print(json.dumps({{"event": "result", "response": f"实时流完成 {{created['id']}}"}}), flush=True)
            """
        ),
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="StreamCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_stream_cli}" --prompt {{prompt}}',
    )

    turn = agent_model_jobs.start_refine_turn(store, asset_id=None, instruction="做一个加农炮", mcp_port=4178)
    tid = turn["id"]
    deadline = time.monotonic() + 15.0
    final_turn = turn
    while time.monotonic() < deadline:
        cur = agent_cli.get_live_turn(tid)
        assert cur is not None
        final_turn = cur
        if cur["status"] != "running":
            break
        time.sleep(0.05)

    assert final_turn["status"] == "completed"
    assert final_turn["createdNewAsset"] is True
    assert "实时流完成" in final_turn["reply"]
    kinds = [e["kind"] for e in final_turn["events"]]
    assert "thought" in kinds
    assert "tool" in kinds
    assert any(e["kind"] == "tool" and e.get("ok") is True for e in final_turn["events"])

    # Verify Antigravity CLI step_update events (text_delta, thought_delta, tool) parse cleanly
    su_text = agent_cli.parse_stream_line(json.dumps({
        "event": "step_update",
        "step_update": {"step_type": "agent_response", "state": "ACTIVE", "text_delta": "正在修改炮台"},
    }))
    assert su_text == [{"kind": "message", "text": "正在修改炮台", "append": True}]
    su_tool = agent_cli.parse_stream_line(json.dumps({
        "event": "step_update",
        "step_update": {"step_type": "tool", "state": "DONE", "tool_name": "write_file", "duration_seconds": 1.2, "tool_info": {"name": "write_file", "parameters": {"Path": "/tmp/build.py"}}},
    }))
    assert su_tool and su_tool[0]["kind"] == "tool" and su_tool[0]["ok"] is True and "build.py" in su_tool[0]["text"]

    # Verify cancellation stops a sleeping CLI promptly
    fake_slow = tmp_path / "fake_slow.py"
    fake_slow.write_text("import time; print('working...', flush=True); time.sleep(30)\n", encoding="utf-8")
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="SlowCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_slow}" {{prompt}}',
    )
    slow_turn = agent_model_jobs.start_refine_turn(store, asset_id=None, instruction="耗时任务", mcp_port=4178)
    time.sleep(0.2)
    cancelled = agent_cli.cancel_live_turn(slow_turn["id"])
    assert cancelled is not None
    assert cancelled["status"] == "cancelled"


def test_failed_turn_preserves_context_recovers_after_restart_and_retries(tmp_path: Path) -> None:
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    # First run writes a partial marker, emits a conversation_id, and fails with exit code 1.
    # Second run (after simulated server restart) verifies snip_1.png + partial marker still exist, then succeeds.
    flaky_cli = tmp_path / "flaky_cli.py"
    flaky_cli.write_text(
        textwrap.dedent(
            f"""\
            import json, os, sys
            from pathlib import Path
            sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
            from core_daemon.store import Store

            print(json.dumps({{"event": "init", "conversation_id": "conv_resume_77"}}), flush=True)
            marker = Path.cwd() / "partial_state.txt"
            snip = Path.cwd() / "snip_1.png"
            assert snip.is_file(), "snip_1.png must be materialized"
            if not marker.exists():
                marker.write_text("halfway_done", encoding="utf-8")
                print(json.dumps({{"event": "error", "error": "模拟中途失败"}}), flush=True)
                sys.exit(1)
            # Retry path: preserved marker + snip_1.png still exist!
            assert marker.read_text(encoding="utf-8") == "halfway_done"
            s = Store(Path({str(store.root)!r}))
            created = s.import_path(Path({str(chest(tmp_path / "model.glb"))!r}), source="mcp", name="RecoveredModel")
            print(json.dumps({{"event": "result", "response": f"恢复上下文并完成 {{created['id']}}"}}), flush=True)
            """
        ),
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="FlakyCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{flaky_cli}" --prompt {{prompt}}',
    )

    turn = agent_model_jobs.start_refine_turn(
        store,
        asset_id=None,
        instruction="修复加农炮",
        snips=[{"label": "红圈1", "imageDataUrl": _b64_single_image()}],
        mcp_port=4178,
    )
    tid = turn["id"]
    deadline = time.monotonic() + 15.0
    failed_turn = turn
    while time.monotonic() < deadline:
        cur = agent_cli.get_live_turn(tid, store=store)
        assert cur is not None
        failed_turn = cur
        if cur["status"] != "running":
            break
        time.sleep(0.05)

    assert failed_turn["status"] == "failed"
    assert failed_turn["hasContext"] is True
    assert failed_turn["canRetry"] is True
    assert failed_turn["resumeId"] == "conv_resume_77"
    work_dir = store.root / "agent_turns" / tid / "work"
    assert (work_dir / "partial_state.txt").is_file()
    assert (work_dir / "snip_1.png").is_file()

    # Simulate a full server restart: wipe in-memory turn tables!
    with agent_cli._LIVE_TURNS_LOCK:
        agent_cli._LIVE_TURNS.clear()
        agent_cli._LIVE_TURN_CANCELS.clear()

    recovered_list = agent_cli.list_live_turns(store)
    assert any(t["id"] == tid and t["status"] == "failed" and t["hasContext"] and t["canRetry"] for t in recovered_list)

    # Retry from recovered state: reuses preserved work_dir + snip_1.png + partial_state.txt + resumeId
    reopened, raw_ctx, cancel_ev = agent_cli.reopen_live_turn_for_retry(store, tid)
    assert reopened["status"] == "running"
    assert raw_ctx["resumeId"] == "conv_resume_77"
    agent_model_jobs.retry_refine_turn(store, turn_id=tid, raw_ctx=raw_ctx, cancel_ev=cancel_ev, mcp_port=4178)

    deadline = time.monotonic() + 15.0
    done_turn = reopened
    while time.monotonic() < deadline:
        cur = agent_cli.get_live_turn(tid, store=store)
        assert cur is not None
        done_turn = cur
        if cur["status"] != "running":
            break
        time.sleep(0.05)

    assert done_turn["status"] == "completed"
    assert done_turn["createdNewAsset"] is True
    assert "恢复上下文并完成" in done_turn["reply"]
    # After final success, scratch work dir is cleaned up while turn.json history remains
    assert not work_dir.exists()
    assert (store.root / "agent_turns" / tid / "turn.json").is_file()

    # Budget formatting instructs high-poly first, then retopo & normal/AO bake into target cap
    budget_line = agent_model_jobs._format_budget_line({
        "category": "medium_prop",
        "categoryLabel": "中型道具",
        "platform": "pc",
        "maxTriangles": 8000,
        "lodLevels": [1.0, 0.5, 0.25, 0.1],
    })
    assert budget_line is not None
    assert "8,000" in budget_line and "high-poly" in budget_line and "bake" in budget_line

    # Dynamic budget evaluation delegates to user's selected local Agent CLI (not hardcoded 8000)
    fake_estimator = tmp_path / "fake_estimator.py"
    fake_estimator.write_text(
        'import json; print(json.dumps({"maxTriangles": 19500, "category": "architecture", "lodLevels": [1.0, 0.5, 0.25, 0.1], "reason": "多炮台要塞含冰晶结构，建议 PC 低模上限 19,500 面"}))\n',
        encoding="utf-8",
    )
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="EstimatorCLI",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{fake_estimator}" --prompt {{prompt}}',
    )
    est = agent_model_jobs.estimate_modeling_budget(store, prompt="冰霜科幻要塞", platform="pc")
    assert est["source"] == "agent"
    assert est["maxTriangles"] == 19500
    assert est["category"] == "architecture"
    assert "19,500" in est["reason"]

    # Missing inputs or failing estimator raises Problem instead of returning a silent fallback.
    with pytest.raises(Problem):
        agent_model_jobs.estimate_modeling_budget(store, platform="pc")
    bad_estimator = tmp_path / "bad_estimator.py"
    bad_estimator.write_text('import sys; sys.exit(1)\n', encoding="utf-8")
    agent_cli.save_cli_settings(
        store,
        preferred_cli="custom",
        allow_unrestricted={"custom": True},
        custom_cli_name="BrokenEstimator",
        custom_cli_command=sys.executable,
        custom_cli_args=f'"{bad_estimator}" --prompt {{prompt}}',
    )
    with pytest.raises(Problem):
        agent_model_jobs.estimate_modeling_budget(store, prompt="冰霜科幻要塞", platform="pc")


def test_single_asset_and_agent_jobs_reconcile_idle_and_finished_turn(tmp_path: Path) -> None:
    import os
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    # Even when CLI total timeout is 60 min, an idle orphaned single-asset MCP job (> 10 min) reconciles to failed.
    agent_cli.save_cli_settings(store, timeout_minutes=60)
    sa_idle = "sa_aaaaaaaaaaaaaaaaaaaa"
    sa_dir = store.exports / "single_assets" / sa_idle
    sa_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(sa_dir / "concept.png")
    jf = sa_dir / "job.json"
    jf.write_text(json.dumps({"id": sa_idle, "name": "StaleFortress", "stage": "planning", "revisions": []}), encoding="utf-8")
    stale_ts = time.time() - (agent_model_jobs.MCP_IDLE_TIMEOUT_SECONDS + 30)
    os.utime(jf, (stale_ts, stale_ts))

    found_idle = agent_model_jobs.get_job(store, sa_idle)
    assert found_idle["stage"] == "failed"

    # While an active lock is held by a live PID, the job stays modeling regardless of mtime.
    (sa_dir / "active").write_text(str(os.getpid()), encoding="utf-8")
    assert agent_model_jobs.get_job(store, sa_idle)["stage"] == "modeling"
    (sa_dir / "active").unlink()

    # A single-asset job linked to a local CLI turn stays modeling while the turn is running,
    # and immediately reconciles to failed the moment the turn ends without completing the job.
    turn_snap, _ = agent_cli.create_live_turn("build fortress", store=store, scope="model")
    sa_linked = "sa_bbbbbbbbbbbbbbbbbbbb"
    sa_linked_dir = store.exports / "single_assets" / sa_linked
    sa_linked_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(sa_linked_dir / "concept.png")
    (sa_linked_dir / "job.json").write_text(
        json.dumps({"id": sa_linked, "name": "LinkedFortress", "stage": "planning", "revisions": [], "turnId": turn_snap["id"]}),
        encoding="utf-8",
    )
    assert agent_model_jobs.get_job(store, sa_linked)["stage"] == "modeling"

    agent_cli.finish_live_turn(turn_snap["id"], status="failed", error="CLI timed out")
    assert agent_model_jobs.get_job(store, sa_linked)["stage"] == "failed"

    # Same immediate reconciliation for MCP-created am_* task_start jobs bound to a finished turn.
    img_p = tmp_path / "concept.png"
    Image.new("RGB", (160, 160), (40, 80, 120)).save(img_p)
    started = agent_model_jobs.task_start(store, ref_image_path=img_p, name="LinkedTask", turn_id=turn_snap["id"])
    reconciled = agent_model_jobs.get_job(store, started["taskId"])
    assert reconciled["stage"] == "failed"


def test_unified_workshop_agent_turn_and_motion_keyframe_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core_daemon import agent_cli

    store = Store(tmp_path / "data")
    # 1. Verify MCP motion(action="keyframe_build") compiles custom keyframes directly into a skeletal GLB.
    mcp = create_compact_mcp(store)
    raw_res = asyncio.run(
        mcp.call_tool(
            "motion",
            {
                "action": "keyframe_build",
                "name": "HeroSalute",
                "params": {
                    "fps": 30,
                    "duration": 1.2,
                    "poses": [
                        {"time": 0.0, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, 0]}},
                        {"time": 0.6, "root": [0, 0.02, 0], "rotations": {"RightUpperArm": [-75, 10, -25], "RightLowerArm": [0, 0, -95]}},
                        {"time": 1.2, "root": [0, 0, 0], "rotations": {"RightUpperArm": [0, 0, 0]}},
                    ],
                },
            },
        )
    )
    payload = json.loads((raw_res[0] if isinstance(raw_res, tuple) else raw_res)[0].text)
    assert payload["ok"] is True
    assert payload["data"]["poseCount"] == 3
    assert payload["data"]["asset"]["id"]
    assert payload["data"]["asset"]["category"] == "motion_clip"

    # 1b. Verify IK keyframe mode (analytical 2-bone limb IK + jump/crouch + easing) and get_doc sourcePlan roundtrip.
    ik_res = asyncio.run(
        mcp.call_tool(
            "motion",
            {
                "action": "keyframe_build",
                "name": "HammerJumpSlam",
                "params": {
                    "fps": 30,
                    "duration": 1.2,
                    "keyframes": [
                        {
                            "time": 0.0,
                            "ease": "smooth",
                            "pose": {
                                "crouch": 0.08,
                                "hip_shift": [0.0, 0.0],
                                "hips_rot": [0, -15, 0],
                                "left_foot_pos": [0.14, 0.05, 0.12],
                                "right_foot_pos": [-0.14, 0.05, -0.10],
                                "left_hand": {"pos": [0.12, 1.35, 0.28]},
                                "right_hand": {"pos": [-0.08, 1.45, 0.30]},
                            },
                        },
                        {
                            "time": 0.45,
                            "ease": "snap_out",
                            "pose": {
                                "jump": 0.32,
                                "hip_shift": [0.0, 0.45],
                                "chest_rot": [-18, -10, 0],
                                "left_foot_pos": [0.14, 0.35, 0.35],
                                "right_foot_pos": [-0.14, 0.42, 0.55],
                                "left_hand": {"pos": [0.08, 1.95, 0.32]},
                                "right_hand": {"pos": [-0.08, 2.05, 0.35]},
                            },
                        },
                        {
                            "time": 0.8,
                            "ease": "snap_in",
                            "pose": {
                                "crouch": 0.24,
                                "hip_shift": [0.0, 0.85],
                                "chest_rot": [28, 18, 0],
                                "left_foot_pos": [0.16, 0.05, 0.98],
                                "right_foot_pos": [-0.16, 0.05, 0.65],
                                "left_hand": {"pos": [0.06, 0.42, 1.28]},
                                "right_hand": {"pos": [-0.08, 0.52, 1.32]},
                            },
                        },
                    ],
                },
            },
        )
    )
    ik_payload = json.loads((ik_res[0] if isinstance(ik_res, tuple) else ik_res)[0].text)
    assert ik_payload["ok"] is True
    assert ik_payload["data"]["mode"] == "ik"
    assert ik_payload["data"]["poseCount"] == 3
    ik_id = ik_payload["data"]["asset"]["id"]
    assert ik_payload["data"]["asset"]["category"] == "motion_clip"

    doc_res = asyncio.run(mcp.call_tool("motion", {"action": "get_doc", "asset_id": ik_id}))
    doc_payload = json.loads((doc_res[0] if isinstance(doc_res, tuple) else doc_res)[0].text)
    assert doc_payload["ok"] is True
    assert doc_payload["data"]["sourceMode"] == "ik"
    assert len(doc_payload["data"]["sourcePlan"]["keyframes"]) == 3

    # 2. Verify ONE unified endpoint POST /production/agent-cli/turn serves motion/vfx/sfx/ui with exact scope isolation.
    captured_scopes: list[str] = []

    def _fake_run_mcp_turn(st, instruction, **kwargs):
        captured_scopes.append(str(kwargs.get("scope")))
        return {"cli": "custom", "label": "MockCLI", "reply": f"done:{kwargs.get('scope')}", "toolLogs": [], "resumed": False}

    monkeypatch.setattr(agent_cli, "resolve_cli", lambda st, req=None, which_fn=None: ("custom", sys.executable))
    monkeypatch.setattr(agent_cli, "active_cli_label", lambda st, cli=None: "MockCLI")
    monkeypatch.setattr(agent_cli, "run_mcp_turn", _fake_run_mcp_turn)

    app = create_app(store, "test-token")
    client = TestClient(app, client=("127.0.0.1", 5000))
    hdrs = {"Authorization": "Bearer test-token"}

    for sc in ("motion", "sfx", "vfx", "ui"):
        resp = client.post(
            "/production/agent-cli/turn",
            json={"scope": sc, "prompt": f"test {sc}", "context": {"assetId": "a1"}},
            headers=hdrs,
        )
        assert resp.status_code == 200, resp.text
        tid = resp.json()["turn"]["id"]
        deadline = time.monotonic() + 5.0
        final = resp.json()["turn"]
        while time.monotonic() < deadline and final["status"] == "running":
            time.sleep(0.03)
            final = client.get(f"/production/agent-cli/turns/{tid}", headers=hdrs).json()["turn"]
        assert final["status"] == "completed"
        assert final["reply"] == f"done:{sc}"
    assert captured_scopes == ["motion", "sfx", "vfx", "ui"]

    # 3. Verify POST /mcp initialize handshakes cleanly and records connected client sources in /mcp/activity.
    with TestClient(app, client=("127.0.0.1", 5000)) as live_client:
        init_resp = live_client.post(
            "/mcp?scope=motion",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "antigravity", "version": "1.9.0"},
                },
            },
            headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json"},
        )
        assert init_resp.status_code == 200, init_resp.text
        snap = live_client.get("/mcp/activity", headers=hdrs).json()
        assert any(
            c["name"] == "Antigravity" and c["version"] == "1.9.0" and c["scope"] == "motion" and c["active"]
            for c in snap["clients"]
        )

    # 4. Verify unified retry context & fresh MCP mounting works across ALL CLIs (agy, claude, codex, etc.).
    (tmp_path / "draft_poses.json").write_text("{}", encoding="utf-8")
    prefix = agent_cli._build_retry_context_prefix(
        tmp_path,
        prev_events=[
            {"kind": "tool", "ok": True, "text": "motion · keyframe_build (HeroSalute)"},
            {"kind": "error", "text": "server restarted"},
        ],
        prev_resume_id="53a74228-b6df-4652-acac-15d5c533ee12",
        cli_name="claude",
    )
    assert "Fresh MCP retry session" in prefix
    assert "draft_poses.json" in prefix
    assert "motion · keyframe_build" in prefix
    for cli_id in ("antigravity", "claude", "codex", "gemini", "cursor", "opencode", "qwen", "copilot", "custom"):
        cmd, env_out, _cfg = agent_cli.build_mcp_command(
            cli_id,
            cli_id,
            prefix + "finish motion",
            tmp_path,
            "http://127.0.0.1:4178/mcp?scope=motion",
            "tok",
            resume_id=None,
        )
        assert "--conversation" not in cmd and "--resume" not in cmd
        assert env_out.get("ASSETSTUDIO_MCP_URL") == "http://127.0.0.1:4178/mcp?scope=motion"





