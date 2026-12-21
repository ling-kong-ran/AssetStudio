"""Tests for single-component isolated retry and data-driven per-component post-modeling steps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from core_daemon import component_contracts, component_parallel, component_steps
from core_daemon.store import Store, file_digest

from _component_parallel_helpers import (
    make_box_glb,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def test_failing_component_retried_alone_without_restarting_siblings(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_retry_00001111"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_retry.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(
        tmp_path / "fake_retry.py",
        trace_file=trace_file,
        glb_source=box_glb,
        fail_once_ids=["comp_1"],
    )

    manifest = make_manifest(
        job_id,
        tmp_path,
        [
            {"id": "comp_0", "centerYUp": [0.0, 0.5, 0.0]},
            {"id": "comp_1", "centerYUp": [0.6, 0.5, 0.0]},
            {"id": "comp_2", "centerYUp": [1.2, 0.5, 0.0]},
        ],
    )
    decision = component_contracts.decide_parallel_mode(manifest, job_mode_override="parallel")
    state = component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=3)

    component_parallel.run_components_parallel(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        state=state,
        cli_name="claude",
        cli_exe=sys.executable,
        concurrency=3,
        component_timeout_s=30.0,
        run_post_steps=False,
        build_cmd_fn=patched_builder(fake),
    )

    assert all(row["state"] == "done" for row in state["components"].values())
    assert state["components"]["comp_0"]["attempts"] == 1
    assert state["components"]["comp_1"]["attempts"] == 2
    assert state["components"]["comp_2"]["attempts"] == 1

    starts = [e for e in read_trace(trace_file) if e["kind"] == "component_start"]
    assert [e["component_id"] for e in starts].count("comp_0") == 1
    assert [e["component_id"] for e in starts].count("comp_1") == 2
    assert [e["component_id"] for e in starts].count("comp_2") == 1
    # Retry receives the previous failure reason in its own prompt
    comp1_runs = [e for e in starts if e["component_id"] == "comp_1"]
    assert "SIMULATED_FAILURE" in comp1_runs[1]["instruction"]


def test_data_driven_post_steps_fresh_review_retry_and_custom_material_step_slot_in(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_steps_00002222"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_steps.jsonl"
    base_glb = make_box_glb(tmp_path / "base_box.glb", size=(0.8, 0.8, 0.8), color=(90, 140, 210, 255))
    baked_glb = make_box_glb(tmp_path / "baked_box.glb", size=(0.8, 0.8, 0.8), color=(210, 120, 60, 255))
    fake = write_fake_parallel_cli(
        tmp_path / "fake_steps.py",
        trace_file=trace_file,
        glb_source=base_glb,
        review_reject_once_id="core",
        custom_step_glb=baked_glb,
    )

    # Slot in both a custom daemon step AND a fresh-run material-first step purely via JSON data
    custom_daemon_ran: list[str] = []
    component_steps.register_step_handler(
        "test_custom_uv_audit",
        lambda ctx: (custom_daemon_ran.append(ctx["contract"]["id"]), {"ok": True, "checked": True})[1],
    )
    steps = component_steps.load_component_steps()
    for s in steps:
        if s["id"] == "shape_check":
            s["config"] = {"minSilhouetteIoU": 0.0, "warnSilhouetteIoU": 0.0}
    steps.insert(
        3,
        {
            "id": "custom_uv_audit",
            "label": "自定义 UV 核对",
            "uiState": "checking",
            "execution": "daemon",
            "handler": "test_custom_uv_audit",
            "required": True,
            "enabled": True,
        },
    )
    steps.insert(
        4,
        {
            "id": "material_first_bake",
            "label": "材质先行烘焙",
            "uiState": "checking",
            "execution": "fresh_run",
            "stageMasterGlb": True,
            "collectOutput": True,
            "required": True,
            "enabled": True,
            "promptTemplate": "Bake textures for `{component_id}` using master.glb and contract.json.",
        },
    )
    steps_file = tmp_path / "custom_steps.json"
    steps_file.write_text(json.dumps({"version": 1, "steps": steps}), encoding="utf-8")

    manifest = make_manifest(
        job_id,
        tmp_path,
        [{"id": "core", "centerYUp": [0.0, 0.5, 0.0], "sizeYUp": [0.8, 0.8, 0.8]}],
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
        post_steps_fn=lambda **kw: component_steps.run_post_modeling_steps(**kw, steps_path=steps_file),
        build_cmd_fn=patched_builder(fake),
    )

    row = state["components"]["core"]
    assert row["state"] == "done", f"Unexpected error: {row.get('error')}"
    # Fresh component_review rejected attempt 1 -> retried alone -> passed attempt 2
    assert row["attempts"] == 2
    assert "custom_uv_audit" in row["completedSteps"]
    assert "material_first_bake" in row["completedSteps"]
    assert "component_review" in row["completedSteps"]
    assert len(custom_daemon_ran) == 2
    # Final master.glb reflects the updated GLB produced by the slotted-in material_first_bake fresh_run step
    assert row["masterSha256"] == file_digest(baked_glb)

    events = read_trace(trace_file)
    model_cwds = {e["cwd"] for e in events if e["kind"] == "component_start"}
    review_evs = [e for e in events if e["kind"] == "review"]
    custom_evs = [e for e in events if e["kind"] == "fresh_custom_step"]
    assert len(review_evs) == 2
    assert len(custom_evs) == 2
    # Every fresh run had its own distinct scratch dir and deleted it BEFORE completing
    for ev in review_evs + custom_evs:
        assert ev["cwd"] not in model_cwds
        assert not Path(ev["cwd"]).exists()
