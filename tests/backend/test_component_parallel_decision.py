"""Tests for mode setting (auto/off), data-driven complexity thresholds, recorded reason, and launch hand-off."""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import agent_cli, agent_model_jobs, component_contracts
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


def test_parallel_settings_roundtrip(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")

    def current(settings: dict) -> tuple:
        return settings["componentParallelMode"], settings["componentParallelConcurrency"]

    assert current(agent_cli.get_cli_settings(store)) == ("off", 3)
    headers = {"Authorization": "Bearer tok"}
    with TestClient(create_app(store, "tok")) as client:
        saved = client.put(
            "/production/agent-model/settings",
            headers=headers,
            json={"componentParallelMode": "auto", "componentParallelConcurrency": 4},
        )
        assert saved.status_code == 200 and current(saved.json()) == ("auto", 4)
        capabilities = client.get("/production/agent-model/capabilities", headers=headers)
        assert capabilities.status_code == 200 and current(capabilities.json()) == ("auto", 4)
    agent_cli.save_cli_settings(store, component_parallel_mode="off", component_parallel_concurrency=2)
    assert current(agent_cli.get_cli_settings(store)) == ("off", 2)


def _parts(count: int, details: int = 1) -> list[dict]:
    return [
        {"id": f"part_{i}", "details": [f"d{n}" for n in range(details)], "centerYUp": [i * 0.6, 0.5, 0.0]}
        for i in range(count)
    ]


REPEATED = [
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
]


def test_auto_mode_follows_the_budget_thresholds(tmp_path: Path) -> None:
    limits = component_contracts.load_parallel_thresholds()
    enough, heavy = limits["minDistinctComponents"], limits["maxSingleContextDetailLoad"]

    def decide(specs: list[dict], setting: str = "auto", **kwargs) -> tuple:
        manifest = make_manifest("am_decision", tmp_path, specs)
        decision = component_contracts.decide_parallel_mode(manifest, setting_mode=setting, **kwargs)
        assert decision["reason"]
        return decision["mode"], decision["source"]

    assert decide(_parts(enough - 1)) == ("serial", "auto")
    assert decide(_parts(enough)) == ("parallel", "auto")
    assert decide(REPEATED) == ("parallel", "auto")
    assert decide(_parts(2, details=heavy)) == ("parallel", "auto")
    # The limits come from the budgets data.
    looser = {"componentParallel": {"minDistinctComponents": enough + 1, "maxSingleContextDetailLoad": 50}}
    assert decide(_parts(enough), budgets=looser) == ("serial", "auto")
    # The setting turns it off, and an explicit choice for one job wins over both.
    assert decide(_parts(enough), "off") == ("serial", "setting")
    assert decide(_parts(2), "off", job_mode_override="parallel") == ("parallel", "job_override")
    assert decide(_parts(enough), job_mode_override="off") == ("serial", "job_override")


@pytest.mark.parametrize("setting", ["auto", "off"])
def test_launch_hands_over_to_parallel_runs_only_when_decided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    store = Store(tmp_path / "data")
    agent_cli.save_cli_settings(store, component_parallel_mode=setting)
    monkeypatch.setattr(agent_model_jobs, "resolve_cli", lambda _s, _c=None: ("claude", sys.executable))
    job_id = agent_model_jobs.task_start(
        store,
        ref_image_path=make_dummy_sheet(tmp_path / "fortress.png"),
        prompt="Fortress with keep and 2 turrets",
        component_workflow=True,
    )["taskId"]
    manifest = make_manifest(job_id, tmp_path, REPEATED)
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode=setting)
    assert decision["mode"] == {"auto": "parallel", "off": "serial"}[setting]

    # The planning agent leaves the contracts and the decision behind and exits.
    planned = tmp_path / "planned.json"
    planned.write_text(json.dumps({"manifest": manifest, "decision": decision}), encoding="utf-8")
    planner = tmp_path / "fake_planner.py"
    planner.write_text(
        textwrap.dedent(
            f"""\
            import json
            from pathlib import Path
            job_dir = Path({str(store.root / "agent_model_jobs" / job_id)!r})
            planned = json.loads(Path({str(planned)!r}).read_text(encoding="utf-8"))
            (job_dir / "contracts").mkdir(parents=True, exist_ok=True)
            (job_dir / "contracts" / "manifest.json").write_text(
                json.dumps({{**planned["manifest"], "decision": planned["decision"]}}), encoding="utf-8")
            job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
            job["parallelDecision"] = planned["decision"]
            (job_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )
    build_cli, run_parallel = agent_model_jobs._build_cli_command, agent_model_jobs.run_component_parallel_job

    def planner_command(*args, **kwargs):
        _cmd, extra_env, cfg = build_cli(*args, **kwargs)
        return [sys.executable, str(planner)], extra_env, cfg

    trace_file = tmp_path / "trace.jsonl"
    worker = write_fake_parallel_cli(tmp_path / "fake_worker.py", trace_file=trace_file,
                                     glb_source=make_box_glb(tmp_path / "box.glb"))
    monkeypatch.setattr(agent_model_jobs, "_build_cli_command", planner_command)
    monkeypatch.setattr(
        agent_model_jobs, "run_component_parallel_job",
        lambda *a, **kw: run_parallel(*a, **{**kw, "run_post_steps": False, "build_cmd_fn": patched_builder(worker)}),
    )
    final = agent_model_jobs.launch(store, job_id, cli_name="claude", cli_exe=sys.executable, timeout_s=30.0)

    assert final["parallelDecision"] == decision
    ran = sorted(e["component_id"] for e in read_trace(trace_file) if e["kind"] == "component_start")
    if setting == "off":
        assert ran == []
    else:
        assert final["stage"] == "completed", final.get("error")
        assert final["assetId"] and final["parallel"]["assembly"]["state"] == "done"
        assert ran == ["keep", "turret"]
