"""Tests for resuming after an app restart without redoing already-finished components."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from core_daemon import agent_model_jobs, component_parallel
from core_daemon.store import file_digest

from _component_parallel_helpers import ParallelJob

# Four touching boxes along X, so the assembly clearance check passes.
PARTS = [{"id": f"comp_{i}", "centerYUp": [i * 0.5, 0.25, 0.0]} for i in range(4)]


def test_restart_resumes_without_redoing_finished_components(tmp_path: Path) -> None:
    job = ParallelJob(tmp_path, PARTS)
    # The app died with comp_0 and comp_1 done, comp_2 mid-flight and comp_3 queued.
    rows = job.state["components"]
    for cid in ("comp_0", "comp_1"):
        rec = job.store.import_path(job.glb, name=f"{job.id}_{cid}", source="test")
        master = component_parallel.component_export_dir(job.store, job.id, cid) / "master.glb"
        master.write_bytes(job.glb.read_bytes())
        rows[cid].update(state="done", attempts=1, assetId=rec["id"], masterPath=str(master),
                         masterSha256=file_digest(master))
    rows["comp_2"]["state"] = "modeling"
    component_parallel.save_parallel_state(job.dir, job.state)

    final = job.run_pipeline(resume=True)

    assert final["stage"] == "completed", final.get("error")
    assert final["assembly"]["assetId"]
    assert sorted(e["component_id"] for e in job.events("component_start")) == ["comp_2", "comp_3"]
    # The assembly run gets the two kept components as well as the two new ones.
    (assembly,) = job.events("assembly")
    assert assembly["components"] == ["comp_0.glb", "comp_1.glb", "comp_2.glb", "comp_3.glb"]


def test_reconcile_marks_interrupted_parallel_job_resumable(tmp_path: Path) -> None:
    job = ParallelJob(tmp_path, PARTS)
    job.write_job_json()
    # After a restart no live run owns the job.
    record = agent_model_jobs.get_job(job.store, job.id)
    assert record["stage"] == "failed"
    assert record["canResumeParallel"] is True
    assert record["parallel"]["order"] == [part["id"] for part in PARTS]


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
