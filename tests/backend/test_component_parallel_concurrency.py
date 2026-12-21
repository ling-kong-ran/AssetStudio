"""Tests for concurrency limit enforcement and queuing (N at a time, and 1 = serial)."""
from __future__ import annotations

import sys
from pathlib import Path

from core_daemon import component_contracts, component_parallel
from core_daemon.store import Store

from _component_parallel_helpers import (
    make_box_glb,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def _max_overlap(events: list[dict]) -> int:
    starts = [e for e in events if e["kind"] == "component_start"]
    ends = {e["component_id"]: e["ts"] for e in events if e["kind"] == "component_end"}
    intervals = sorted((s["ts"], ends[s["component_id"]]) for s in starts)
    peak = 0
    for t_start, _t_end in intervals:
        # Sample slightly after start so sub-millisecond boundary jitter doesn't miscount
        overlap = sum(1 for a, b in intervals if a <= t_start + 0.05 < b)
        peak = max(peak, overlap)
    return peak


def test_concurrency_limit_runs_up_to_n_and_queues_rest(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_conc_00001111"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_conc2.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(tmp_path / "fake_c2.py", trace_file=trace_file, glb_source=box_glb, sleep_s=0.35)

    manifest = make_manifest(
        job_id,
        tmp_path,
        [{"id": f"part_{i}", "centerYUp": [i * 0.6, 0.5, 0.0]} for i in range(5)],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")
    state = component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=2)

    component_parallel.run_components_parallel(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        state=state,
        cli_name="claude",
        cli_exe=sys.executable,
        concurrency=2,
        component_timeout_s=30.0,
        run_post_steps=False,
        build_cmd_fn=patched_builder(fake),
    )

    assert all(r["state"] == "done" for r in state["components"].values())
    assert state["runningCount"] == 0
    events = read_trace(trace_file)
    assert len([e for e in events if e["kind"] == "component_start"]) == 5
    peak = _max_overlap(events)
    assert peak == 2, f"Expected peak concurrency 2, got {peak}"


def test_concurrency_one_runs_strictly_one_after_another(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_conc_00002222"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_conc1.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(tmp_path / "fake_c1.py", trace_file=trace_file, glb_source=box_glb, sleep_s=0.2)

    manifest = make_manifest(
        job_id,
        tmp_path,
        [{"id": f"seq_{i}", "centerYUp": [i * 0.6, 0.5, 0.0]} for i in range(3)],
    )
    decision = component_contracts.decide_parallel_mode(manifest, job_mode_override="parallel")
    state = component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=1)

    component_parallel.run_components_parallel(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        state=state,
        cli_name="claude",
        cli_exe=sys.executable,
        concurrency=1,
        component_timeout_s=30.0,
        run_post_steps=False,
        build_cmd_fn=patched_builder(fake),
    )

    assert all(r["state"] == "done" for r in state["components"].values())
    events = read_trace(trace_file)
    assert _max_overlap(events) == 1
    starts = [e["component_id"] for e in events if e["kind"] == "component_start"]
    assert starts == ["seq_0", "seq_1", "seq_2"]
