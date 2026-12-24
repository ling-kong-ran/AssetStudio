"""Tests for mode setting (auto/off), data-driven complexity thresholds, recorded reason, and launch hand-off."""
from __future__ import annotations

import base64
import json
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import agent_cli, agent_model_jobs, component_contracts, component_sheets
from core_daemon.api import create_app
from core_daemon.store import Store

from _component_parallel_helpers import (
    make_box_glb,
    make_dummy_sheet,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def test_settings_roundtrip_and_auto_decision_from_budgets_data(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    defaults = agent_cli.get_cli_settings(store)
    assert defaults["componentParallelMode"] == "off"
    assert defaults["componentParallelConcurrency"] == 3

    saved = agent_cli.save_cli_settings(store, component_parallel_mode="off", component_parallel_concurrency=2)
    assert saved["componentParallelMode"] == "off"
    assert saved["componentParallelConcurrency"] == 2
    assert agent_cli.get_cli_settings(store)["componentParallelMode"] == "off"

    # HTTP route round-trip (GET capabilities + PUT settings)
    app = create_app(store, "tok")
    with TestClient(app) as client:
        r = client.put(
            "/production/agent-model/settings",
            headers={"Authorization": "Bearer tok"},
            json={"componentParallelMode": "auto", "componentParallelConcurrency": 4},
        )
        assert r.status_code == 200
        assert r.json()["componentParallelMode"] == "auto"
        assert r.json()["componentParallelConcurrency"] == 4

        caps = client.get("/production/agent-model/capabilities", headers={"Authorization": "Bearer tok"})
        assert caps.status_code == 200
        assert caps.json()["componentParallelMode"] == "auto"
        assert caps.json()["componentParallelConcurrency"] == 4

    # Thresholds come from game_budgets.json data (not hardcoded)
    thresholds = component_contracts.load_parallel_thresholds()
    assert thresholds["minDistinctComponents"] == 4
    assert thresholds["triggerOnRepeatedComponent"] is True
    assert thresholds["maxSingleContextDetailLoad"] == 12

    # 1) Simple 2-part model -> auto serial with one-line recorded reason
    simple = make_manifest(
        "am_dec_simple",
        tmp_path,
        [
            {"id": "base", "details": ["flat top"], "centerYUp": [0.0, 0.25, 0.0]},
            {"id": "cap", "details": ["round lid"], "centerYUp": [0.0, 0.75, 0.0]},
        ],
    )
    d_simple = component_contracts.decide_parallel_mode(simple, setting_mode="auto")
    assert d_simple["mode"] == "serial"
    assert d_simple["source"] == "auto"
    assert d_simple["reason"]

    # 2) 4+ distinct components -> auto parallel
    four = make_manifest(
        "am_dec_four",
        tmp_path,
        [{"id": f"part_{i}", "centerYUp": [i * 0.6, 0.5, 0.0]} for i in range(4)],
    )
    d_four = component_contracts.decide_parallel_mode(four, setting_mode="auto")
    assert d_four["mode"] == "parallel"
    assert d_four["source"] == "auto"
    assert d_four["reason"]

    # 3) Repeated component -> auto parallel
    repeated = make_manifest(
        "am_dec_rep",
        tmp_path,
        [
            {"id": "keep", "centerYUp": [0.0, 0.5, 0.0], "sizeYUp": [1.0, 1.0, 1.0]},
            {
                "id": "turret",
                "centerYUp": [-0.6, 0.5, -0.6],
                "sizeYUp": [0.3, 0.9, 0.3],
                "placements": [
                    {"id": "turret_nw", "centerYUp": [-0.6, 0.5, -0.6], "rotationYDeg": 0},
                    {"id": "turret_ne", "centerYUp": [0.6, 0.5, -0.6], "rotationYDeg": 90},
                ],
            },
        ],
    )
    d_rep = component_contracts.decide_parallel_mode(repeated, setting_mode="auto")
    assert d_rep["mode"] == "parallel"
    assert d_rep["source"] == "auto"

    # 4) High detail load exceeding budgets data threshold -> auto parallel even with 2 distinct parts
    heavy = make_manifest(
        "am_dec_heavy",
        tmp_path,
        [
            {"id": "body", "details": [f"d{i}" for i in range(8)], "centerYUp": [0.0, 0.25, 0.0]},
            {"id": "head", "details": [f"h{i}" for i in range(8)], "centerYUp": [0.0, 0.75, 0.0]},
        ],
    )
    d_heavy = component_contracts.decide_parallel_mode(heavy, setting_mode="auto")
    assert d_heavy["mode"] == "parallel"
    assert d_heavy["metrics"]["detailLoad"] > thresholds["maxSingleContextDetailLoad"]

    # 5) Custom budgets override proves thresholds are driven by data
    d_custom = component_contracts.decide_parallel_mode(
        four,
        setting_mode="auto",
        budgets={"componentParallel": {"minDistinctComponents": 6, "maxSingleContextDetailLoad": 50}},
    )
    assert d_custom["mode"] == "serial"

    # 6) Off switch forces serial; explicit per-job override wins over setting
    d_off = component_contracts.decide_parallel_mode(four, setting_mode="off")
    assert d_off["mode"] == "serial" and d_off["source"] == "setting"
    assert component_contracts.decide_parallel_mode(simple, setting_mode="off", job_mode_override="parallel")["mode"] == "parallel"
    assert component_contracts.decide_parallel_mode(four, setting_mode="auto", job_mode_override="off")["mode"] == "serial"


def test_launch_auto_handoff_to_parallel_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = Store(tmp_path / "data")
    ref_img = make_dummy_sheet(tmp_path / "fortress.png")
    box_glb = make_box_glb(tmp_path / "box.glb", size=(1.0, 1.0, 1.0))
    trace_file = tmp_path / "trace_handoff.jsonl"
    fake_worker = write_fake_parallel_cli(tmp_path / "fake_worker.py", trace_file=trace_file, glb_source=box_glb)

    monkeypatch.setattr(component_sheets, "resolve_image_backend", lambda _s: ("fake", {}))
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda _s, _c=None: ("claude", sys.executable))
    monkeypatch.setattr(agent_model_jobs, "resolve_cli", lambda _s, _c=None: ("claude", sys.executable))

    # Create job via task_start (agent-driven) with component_workflow=True and explicit parallel_mode="auto"
    started = agent_model_jobs.task_start(
        store,
        ref_image_path=ref_img,
        prompt="Fortress with keep and 2 turrets",
        component_workflow=True,
        parallel_mode="auto",
        parallel_concurrency=2,
    )
    job_id = started["taskId"]
    job_dir = store.root / "agent_model_jobs" / job_id

    manifest = make_manifest(
        job_id,
        tmp_path,
        [
            {"id": "keep", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {
                "id": "turret",
                "centerYUp": [-0.35, 0.75, 0.0],
                "sizeYUp": [0.3, 0.5, 0.3],
                "placements": [
                    {"id": "turret_l", "centerYUp": [-0.35, 0.75, 0.0], "rotationYDeg": 0},
                    {"id": "turret_r", "centerYUp": [0.35, 0.75, 0.0], "rotationYDeg": 180},
                ],
            },
        ],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")
    assert decision["mode"] == "parallel"
    manifest_src = tmp_path / "planned_manifest.json"
    manifest_src.write_text(json.dumps(manifest), encoding="utf-8")
    decision_src = tmp_path / "planned_decision.json"
    decision_src.write_text(json.dumps(decision), encoding="utf-8")

    # Fake planning CLI that writes contracts + parallelDecision via stdlib and exits cleanly
    planner_script = tmp_path / "fake_planner.py"
    planner_script.write_text(
        textwrap.dedent(
            f"""\
            import json
            from pathlib import Path
            jd = Path({str(job_dir)!r})
            manifest = json.loads(Path({str(manifest_src)!r}).read_text(encoding="utf-8"))
            decision = json.loads(Path({str(decision_src)!r}).read_text(encoding="utf-8"))
            cdir = jd / "contracts"
            cdir.mkdir(parents=True, exist_ok=True)
            for comp in manifest["components"]:
                clean = {{k: v for k, v in comp.items() if k != "sourceSheetPath" and not k.startswith("_")}}
                (cdir / f"{{comp['id']}}.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
            (cdir / "manifest.json").write_text(json.dumps({{**manifest, "decision": decision}}, ensure_ascii=False, indent=2), encoding="utf-8")
            jp = jd / "job.json"
            raw = json.loads(jp.read_text(encoding="utf-8"))
            raw["parallelDecision"] = decision
            jp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )

    orig_build_cli = agent_model_jobs._build_cli_command

    def _fake_planner_cmd(store, cli_name, cli_exe, instruction, jdir, mcp_url, mcp_token, **kwargs):
        _c, extra_env, cfg = orig_build_cli(store, cli_name, cli_exe, instruction, jdir, mcp_url, mcp_token, **kwargs)
        return [sys.executable, str(planner_script)], extra_env, cfg

    monkeypatch.setattr(agent_model_jobs, "_build_cli_command", _fake_planner_cmd)

    orig_run_parallel = agent_model_jobs.run_component_parallel_job

    def _patched_run_parallel(*args, **kwargs):
        kwargs["run_post_steps"] = False
        kwargs["build_cmd_fn"] = patched_builder(fake_worker)
        return orig_run_parallel(*args, **kwargs)

    monkeypatch.setattr(agent_model_jobs, "run_component_parallel_job", _patched_run_parallel)

    final_job = agent_model_jobs.launch(store, job_id, cli_name="claude", cli_exe=sys.executable, timeout_s=30.0)
    assert final_job["stage"] == "completed", f"Unexpected error: {final_job.get('error')}"
    assert final_job["assetId"]
    assert final_job["parallelDecision"]["mode"] == "parallel"
    assert final_job["parallelDecision"]["reason"]
    assert final_job["parallel"]["assembly"]["state"] == "done"

    events = read_trace(trace_file)
    ran = [e["component_id"] for e in events if e["kind"] == "component_start"]
    assert sorted(ran) == ["keep", "turret"]


def test_off_switch_does_not_trigger_parallel_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = Store(tmp_path / "data")
    agent_cli.save_cli_settings(store, component_parallel_mode="off")
    ref_img = make_dummy_sheet(tmp_path / "fortress.png")

    monkeypatch.setattr(agent_cli, "resolve_cli", lambda _s, _c=None: ("claude", sys.executable))
    monkeypatch.setattr(agent_model_jobs, "resolve_cli", lambda _s, _c=None: ("claude", sys.executable))

    started = agent_model_jobs.task_start(
        store,
        ref_image_path=ref_img,
        prompt="Four components with setting off",
        component_workflow=True,
    )
    job_id = started["taskId"]
    job_dir = store.root / "agent_model_jobs" / job_id

    manifest = make_manifest(
        job_id,
        tmp_path,
        [{"id": f"p_{i}", "centerYUp": [i * 0.5, 0.25, 0.0]} for i in range(4)],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="off")
    assert decision["mode"] == "serial"
    assert decision["source"] == "setting"

    parallel_called = []
    monkeypatch.setattr(agent_model_jobs, "run_component_parallel_job", lambda *a, **kw: parallel_called.append(True))

    # Planner writes serial decision + contracts, exits without completing
    manifest_src = tmp_path / "serial_manifest.json"
    manifest_src.write_text(json.dumps(manifest), encoding="utf-8")
    decision_src = tmp_path / "serial_decision.json"
    decision_src.write_text(json.dumps(decision), encoding="utf-8")
    planner_script = tmp_path / "fake_serial_planner.py"
    planner_script.write_text(
        textwrap.dedent(
            f"""\
            import json
            from pathlib import Path
            jd = Path({str(job_dir)!r})
            manifest = json.loads(Path({str(manifest_src)!r}).read_text(encoding="utf-8"))
            decision = json.loads(Path({str(decision_src)!r}).read_text(encoding="utf-8"))
            cdir = jd / "contracts"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "manifest.json").write_text(json.dumps({{**manifest, "decision": decision}}, ensure_ascii=False, indent=2), encoding="utf-8")
            jp = jd / "job.json"
            raw = json.loads(jp.read_text(encoding="utf-8"))
            raw["parallelDecision"] = decision
            jp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )

    orig_build_cli = agent_model_jobs._build_cli_command
    monkeypatch.setattr(
        agent_model_jobs,
        "_build_cli_command",
        lambda store, cli_name, cli_exe, instruction, jdir, mcp_url, mcp_token, **kw: (
            [sys.executable, str(planner_script)],
            orig_build_cli(store, cli_name, cli_exe, instruction, jdir, mcp_url, mcp_token, **kw)[1],
            orig_build_cli(store, cli_name, cli_exe, instruction, jdir, mcp_url, mcp_token, **kw)[2],
        ),
    )

    res = agent_model_jobs.launch(store, job_id, cli_name="claude", cli_exe=sys.executable, timeout_s=30.0)
    assert not parallel_called
    assert res["parallelDecision"]["mode"] == "serial"
    assert res["parallelDecision"]["source"] == "setting"
