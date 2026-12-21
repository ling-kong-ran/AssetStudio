"""Tests for hand-over from isolated component runs to isolated assembly run within job-isolation rules."""
from __future__ import annotations

import json
import sys
import urllib.parse
from pathlib import Path

from core_daemon import agent_cli, component_contracts, component_parallel_assembly
from core_daemon.store import Store

from _component_parallel_helpers import (
    make_box_glb,
    make_dummy_sheet,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def test_handoff_to_assembly_obeys_isolation_and_cleanup_order(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_handoff_0001"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    concept = make_dummy_sheet(job_dir / "reference.png")
    trace_file = tmp_path / "trace_handoff.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(tmp_path / "fake_handoff.py", trace_file=trace_file, glb_source=box_glb)

    manifest = make_manifest(
        job_id,
        tmp_path,
        [
            {"id": "base", "centerYUp": [0.0, 0.25, 0.0], "sizeYUp": [1.0, 0.5, 1.0]},
            {
                "id": "turret",
                "centerYUp": [-0.35, 0.75, 0.0],
                "sizeYUp": [0.3, 0.5, 0.3],
                "placements": [
                    {"id": "turret_l", "center_y_up": [-0.35, 0.75, 0.0], "rotation_y_deg": 0},
                    {"id": "turret_r", "center_y_up": [0.35, 0.75, 0.0], "rotation_y_deg": 180},
                ],
            },
        ],
    )
    decision = component_contracts.decide_parallel_mode(manifest, setting_mode="auto")
    assert decision["mode"] == "parallel"

    final_state = component_parallel_assembly.execute_component_parallel_pipeline(
        store,
        job_id=job_id,
        job_dir=job_dir,
        manifest=manifest,
        decision=decision,
        cli_name="claude",
        cli_exe=sys.executable,
        concept_image_path=concept,
        concurrency=2,
        component_timeout_s=30.0,
        assembly_timeout_s=30.0,
        run_post_steps=False,
        run_assembly_agent=True,
        build_cmd_fn=patched_builder(fake),
    )

    assert final_state["stage"] == "completed", f"Unexpected error: {final_state.get('error')}"
    asm = final_state["assembly"]
    assert asm["state"] == "done"
    assert asm["assetId"]
    # Standard downstream delivery format identical to serial mode
    delivery_path = Path(asm["delivery"]["path"])
    report_path = Path(asm["reportPath"])
    assert delivery_path.is_file()
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["lods"] and len(report["lods"]) == 3
    assert store.asset_path(asm["assetId"]).is_file()

    # Check hand-over went through exports/asset store and assembly got its OWN isolated scratch dir
    events = read_trace(trace_file)
    comp_cwds = {Path(e["cwd"]).resolve() for e in events if e["kind"] == "component_start"}
    asm_evs = [e for e in events if e["kind"] == "assembly"]
    assert len(asm_evs) == 1
    asm_ev = asm_evs[0]
    asm_cwd = Path(asm_ev["cwd"]).resolve()

    scratch_root = agent_cli.agent_scratch_root(store).resolve()
    assert asm_cwd.is_relative_to(scratch_root)
    assert asm_cwd not in comp_cwds
    # All scratch dirs (component + assembly) are deleted BEFORE marked done (Binding Constraint #2)
    assert not asm_cwd.exists()
    assert all(not p.exists() for p in comp_cwds)

    # Assembly's MCP URL carries its own workdir=
    qs = urllib.parse.parse_qs(urllib.parse.urlsplit(asm_ev["mcp_url"]).query)
    assert qs["run"] == ["app"] and qs["workdir"] == [str(asm_cwd)]

    # Assembly received all unique finished GLBs, concept image, candidate assembly, and contracts
    assert asm_ev["components"] == ["base.glb", "turret.glb"]
    assert asm_ev["contract_ids"] == ["base", "turret"]
    assert asm_ev["has_concept"] is True
    assert asm_ev["has_candidate_glb"] is True
    assert asm_ev["interface_ok"] is True

    # Turret was built ONCE even though it has 2 placements!
    comp_ids = [e["component_id"] for e in events if e["kind"] == "component_start"]
    assert comp_ids == sorted(comp_ids) or set(comp_ids) == {"base", "turret"}
    assert comp_ids.count("turret") == 1
    assert comp_ids.count("base") == 1
