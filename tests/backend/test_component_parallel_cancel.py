"""Tests for cancelling a parallel job: active runs terminate immediately and queued components never start."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from core_daemon import component_contracts, component_parallel
from core_daemon.api import create_app
from core_daemon.store import Store

from _component_parallel_helpers import (
    make_box_glb,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def test_cancel_stops_all_active_runs_and_prevents_queued_from_starting(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_cc0011223344"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_cancel.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(tmp_path / "fake_slow.py", trace_file=trace_file, glb_source=box_glb, sleep_s=15.0)

    manifest = make_manifest(
        job_id,
        tmp_path,
        [{"id": f"comp_{i}", "centerYUp": [i * 0.6, 0.5, 0.0]} for i in range(4)],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")
    state = component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=2)
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "id": job_id,
                "name": "Cancel Test",
                "stage": "modeling",
                "source": "ui",
                "componentWorkflow": True,
                "input": {"kind": "image", "prompt": "test"},
                "rounds": [],
            }
        ),
        encoding="utf-8",
    )

    worker = threading.Thread(
        target=component_parallel.run_components_parallel,
        kwargs={
            "store": store,
            "job_id": job_id,
            "job_dir": job_dir,
            "manifest": manifest,
            "state": state,
            "cli_name": "claude",
            "cli_exe": sys.executable,
            "concurrency": 2,
            "component_timeout_s": 30.0,
            "run_post_steps": False,
            "build_cmd_fn": patched_builder(fake),
        },
        daemon=True,
    )
    worker.start()

    # Wait until 2 workers are genuinely running
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        starts = [e for e in read_trace(trace_file) if e["kind"] == "component_start"]
        if len(starts) >= 2:
            break
        time.sleep(0.05)

    # Cancel through the HTTP endpoint just as the UI's "取消全部" button does
    app = create_app(store, "tok")
    with TestClient(app) as client:
        resp = client.post(
            f"/production/agent-model/jobs/{job_id}/cancel",
            headers={"Authorization": "Bearer tok"},
        )
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert resp.json()["job"]["stage"] == "cancelled"

    worker.join(timeout=8.0)
    assert not worker.is_alive()

    final_state = component_parallel.load_parallel_state(job_dir)
    assert final_state["stage"] == "cancelled"
    assert final_state["runningCount"] == 0
    assert all(r["state"] == "cancelled" for r in final_state["components"].values())
    # Only the 2 active components started; the 2 queued ones NEVER started!
    assert len([e for e in read_trace(trace_file) if e["kind"] == "component_start"]) == 2
