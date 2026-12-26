"""Tests for single-component isolated retry and data-driven per-component post-modeling steps."""
from __future__ import annotations

import json
from pathlib import Path

from core_daemon import component_steps
from core_daemon.store import file_digest

from _component_parallel_helpers import ParallelJob, make_box_glb


def test_failing_component_retried_alone_without_restarting_siblings(tmp_path: Path) -> None:
    job = ParallelJob(
        tmp_path, [{"id": f"comp_{i}", "centerYUp": [i * 0.6, 0.5, 0.0]} for i in range(3)], fail_once_id="comp_1"
    )
    rows = job.run_components()

    assert all(row["state"] == "done" for row in rows.values())
    assert {cid: row["attempts"] for cid, row in rows.items()} == {"comp_0": 1, "comp_1": 2, "comp_2": 1}
    starts = job.events("component_start")
    assert sorted(e["component_id"] for e in starts) == ["comp_0", "comp_1", "comp_1", "comp_2"]
    # The retry is told why the previous attempt failed.
    first, retry = [e for e in starts if e["component_id"] == "comp_1"]
    assert "SIMULATED_FAILURE" not in first["instruction"] and "SIMULATED_FAILURE" in retry["instruction"]


def test_data_driven_post_steps_fresh_review_retry_and_custom_material_step_slot_in(tmp_path: Path) -> None:
    baked_glb = make_box_glb(tmp_path / "baked_box.glb", size=(0.5, 0.5, 0.5), color=(210, 120, 60, 255))
    job = ParallelJob(
        tmp_path, [{"id": "core", "centerYUp": [0.0, 0.5, 0.0]}],
        review_reject_once_id="core", custom_step_glb=baked_glb,
    )

    # Add a daemon step and a fresh-run step through the JSON data alone.
    custom_daemon_ran: list[str] = []

    def audit(ctx):
        custom_daemon_ran.append(ctx["contract"]["id"])
        return {"ok": True, "checked": True}

    component_steps.register_step_handler("test_custom_uv_audit", audit)
    steps = component_steps.load_component_steps()
    next(s for s in steps if s["id"] == "shape_check")["config"] = {
        "minSilhouetteIoU": 0.0, "warnSilhouetteIoU": 0.0,
    }
    steps[3:3] = [
        {
            "id": "custom_uv_audit", "label": "UV audit", "uiState": "checking", "required": True, "enabled": True,
            "execution": "daemon", "handler": "test_custom_uv_audit",
        },
        {
            "id": "material_first_bake", "label": "Bake first", "uiState": "checking", "required": True, "enabled": True,
            "execution": "fresh_run", "stageMasterGlb": True, "collectOutput": True,
            "promptTemplate": "Bake textures for `{component_id}` using master.glb and contract.json.",
        },
    ]
    steps_file = tmp_path / "custom_steps.json"
    steps_file.write_text(json.dumps({"version": 1, "steps": steps}), encoding="utf-8")

    row = job.run_components(
        run_post_steps=True,
        post_steps_fn=lambda **kw: component_steps.run_post_modeling_steps(**kw, steps_path=steps_file),
    )["core"]

    assert row["state"] == "done", row.get("error")
    # The fresh review rejected attempt 1, so the component was modelled and checked again.
    assert row["attempts"] == 2
    assert {"custom_uv_audit", "material_first_bake", "component_review"} <= set(row["completedSteps"])
    assert custom_daemon_ran == ["core", "core"]
    # The delivered model is the one the added bake step returned.
    assert row["masterSha256"] == file_digest(baked_glb)

    # The second attempt is shown the version that the review refused, the first one has nothing to be shown.
    first, second = job.events("component_start")
    for side in ("front", "behind"):
        name = f"last_version_{side}.png"
        assert name not in first["files"] and name in second["files"]
        assert f"`{name}` shows the last finished version" in second["instruction"] and name not in first["instruction"]

    reviews, bakes = job.events("review"), job.events("fresh_custom_step")
    assert len(reviews) == len(bakes) == 2
    # Every fresh run has its own scratch dir, deleted before the component completes.
    model_cwds = {e["cwd"] for e in job.events("component_start")}
    for event in reviews + bakes:
        assert event["cwd"] not in model_cwds
        assert not Path(event["cwd"]).exists()
