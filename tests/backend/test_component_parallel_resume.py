"""Tests for resuming after an app restart without redoing already-finished components."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from core_daemon import agent_model_jobs, component_contracts, component_parallel, component_parallel_assembly
from core_daemon.store import Store, file_digest

from _component_parallel_helpers import (
    make_box_glb,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def test_restart_resumes_without_redoing_finished_components(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_resume_00001111"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_resume.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(tmp_path / "fake_resume.py", trace_file=trace_file, glb_source=box_glb)

    # 4 touching boxes along X so assembly clearance passes deterministically
    manifest = make_manifest(
        job_id,
        tmp_path,
        [
            {"id": f"comp_{i}", "centerYUp": [i * 0.5, 0.25, 0.0], "sizeYUp": [0.5, 0.5, 0.5]}
            for i in range(4)
        ],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")
    state = component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=2)

    # Simulate app crash/restart: comp_0 and comp_1 already done, comp_2 mid-flight, comp_3 queued
    for cid in ("comp_0", "comp_1"):
        rec = store.import_path(box_glb, name=f"{job_id}_{cid}", source="test")
        out_p = component_parallel.component_export_dir(store, job_id, cid) / "master.glb"
        out_p.write_bytes(box_glb.read_bytes())
        state["components"][cid].update(
            state="done",
            attempts=1,
            assetId=rec["id"],
            masterPath=str(out_p),
            masterSha256=file_digest(out_p),
        )
    state["components"]["comp_2"]["state"] = "modeling"
    state["components"]["comp_3"]["state"] = "queued"
    component_parallel.save_parallel_state(job_dir, state)

    final_state = component_parallel_assembly.execute_component_parallel_pipeline(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        decision=decision,
        cli_name="claude",
        cli_exe=sys.executable,
        concurrency=2,
        component_timeout_s=30.0,
        assembly_timeout_s=30.0,
        resume=True,
        run_post_steps=False,
        run_assembly_agent=True,
        build_cmd_fn=patched_builder(fake),
    )

    assert final_state["stage"] == "completed", f"Unexpected error: {final_state.get('error')}"
    assert final_state["assembly"]["assetId"]
    events = read_trace(trace_file)
    ran_ids = [e["component_id"] for e in events if e["kind"] == "component_start"]
    # comp_0 and comp_1 MUST NOT be redone
    assert "comp_0" not in ran_ids and "comp_1" not in ran_ids
    assert sorted(ran_ids) == ["comp_2", "comp_3"]

    # Assembly received all 4 finished components (2 preserved + 2 resumed)
    asm_events = [e for e in events if e["kind"] == "assembly"]
    assert len(asm_events) == 1
    assert asm_events[0]["components"] == ["comp_0.glb", "comp_1.glb", "comp_2.glb", "comp_3.glb"]


def test_reconcile_marks_interrupted_parallel_job_resumable(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_aabbccdd1122"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    manifest = make_manifest(
        job_id,
        tmp_path,
        [{"id": f"p_{i}", "centerYUp": [i * 0.5, 0.25, 0.0]} for i in range(4)],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")
    component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=2)
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "id": job_id,
                "name": "Interrupted Parallel Job",
                "stage": "modeling",
                "source": "ui",
                "componentWorkflow": True,
                "input": {"kind": "image", "prompt": "test"},
                "rounds": [],
            }
        ),
        encoding="utf-8",
    )

    # On restart (_LIVE does not contain job_id), get_job reconciles it as resumable
    job = agent_model_jobs.get_job(store, job_id)
    assert job["stage"] == "failed"
    assert job["canResumeParallel"] is True
    assert job["parallel"]["order"] == ["p_0", "p_1", "p_2", "p_3"]


@pytest.mark.parametrize("failures", [2, 99])
def test_state_save_waits_for_a_reader_and_still_reports_a_lasting_failure(tmp_path, monkeypatch, failures) -> None:
    component_parallel.save_parallel_state(tmp_path, {"components": {}, "stage": "building"})
    real_replace, calls = os.replace, []

    def held_open(src, dst):
        calls.append(dst)
        if len(calls) <= failures:
            raise PermissionError(5, "held by a reader")
        real_replace(src, dst)

    monkeypatch.setattr(component_parallel.os, "replace", held_open)
    state = {"components": {}, "stage": "assembling"}
    if failures == 2:
        component_parallel.save_parallel_state(tmp_path, state)
        assert component_parallel.load_parallel_state(tmp_path)["stage"] == "assembling"
    else:
        with pytest.raises(PermissionError):
            component_parallel.save_parallel_state(tmp_path, state)
        assert component_parallel.load_parallel_state(tmp_path)["stage"] == "building"
    assert not list(tmp_path.glob("*.tmp"))
