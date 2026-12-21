"""Tests for strict per-component isolation, workdir= URL, scratch cleanup order, and unrestricted CLI gate."""
from __future__ import annotations

import sys
import urllib.parse
from pathlib import Path

import pytest

from core_daemon import agent_cli, component_contracts, component_parallel
from core_daemon.mcp_compact import MCP_CLIENT_INFO
from core_daemon.store import Problem, Store

from _component_parallel_helpers import (
    make_box_glb,
    make_manifest,
    patched_builder,
    read_trace,
    write_fake_parallel_cli,
)


def test_each_run_receives_only_its_own_contract_and_workdir(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_iso_00001111"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    trace_file = tmp_path / "trace_iso.jsonl"
    box_glb = make_box_glb(tmp_path / "box.glb", size=(0.5, 0.5, 0.5))
    fake = write_fake_parallel_cli(tmp_path / "fake_iso.py", trace_file=trace_file, glb_source=box_glb)

    manifest = make_manifest(
        job_id,
        tmp_path,
        [
            {
                "id": f"comp_{i}",
                "description": f"PRIVATE_BLUEPRINT_{i}",
                "details": [f"UNIQUE_DETAIL_{i}"],
                "centerYUp": [i * 0.6, 0.5, 0.0],
                "sizeYUp": [0.5, 0.5, 0.5],
            }
            for i in range(4)
        ],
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

    assert all(row["state"] == "done" for row in state["components"].values())
    starts = [e for e in read_trace(trace_file) if e["kind"] == "component_start"]
    assert len(starts) == 4

    cwds = [Path(s["cwd"]).resolve() for s in starts]
    assert len(set(cwds)) == 4
    scratch_root = agent_cli.agent_scratch_root(store).resolve()

    for s in starts:
        cid = s["component_id"]
        cwd = Path(s["cwd"]).resolve()
        # Own session dir under <data>/agent_scratch
        assert cwd.is_relative_to(scratch_root)
        # Binding constraint #2: scratch dir is ALREADY deleted before component is marked done
        assert not cwd.exists()
        # Binding constraint #1: workdir= in MCP URL matches this run's own scratch dir
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(s["mcp_url"]).query)
        assert qs["run"] == ["app"]
        assert qs["workdir"] == [str(cwd)]
        # Own contract only — no host path, no sibling descriptions/details/files
        assert s["contract"]["id"] == cid
        assert "sourceSheetPath" not in s["contract"]
        assert "contract.json" in s["files"]
        assert "sheet.png" in s["files"]
        for other_i in range(4):
            other_id = f"comp_{other_i}"
            if other_id != cid:
                assert f"PRIVATE_BLUEPRINT_{other_i}" not in s["instruction"]
                assert f"UNIQUE_DETAIL_{other_i}" not in s["instruction"]
                assert f"{other_id}.json" not in s["files"]
                assert f"{other_id}.glb" not in s["files"]


def test_cross_component_path_refused_with_path_outside_job_dir(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    dir_a = agent_cli.make_scratch_dir(store, "comp_a_")
    dir_b = agent_cli.make_scratch_dir(store, "comp_b_")
    (dir_b / "sibling_script.py").write_text("x = 1\n", encoding="utf-8")
    (dir_b / "sibling_sheet.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    tok = MCP_CLIENT_INFO.set(
        {
            "ip": "127.0.0.1",
            "isRemote": False,
            "source": "local",
            "scope": "model_3d",
            "appRun": True,
            "workDir": str(dir_a),
        }
    )
    try:
        for bad_path, field in ((dir_b / "sibling_script.py", "script_path"), (dir_b / "sibling_sheet.png", "image_path")):
            with pytest.raises(Problem) as err:
                agent_cli.confine_agent_file(store, bad_path, field, assets=True)
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    finally:
        MCP_CLIENT_INFO.reset(tok)
        agent_cli._remove_work_dir(dir_a)
        agent_cli._remove_work_dir(dir_b)


def test_unrestricted_cli_refused_unless_explicitly_allowed(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    job_id = "am_iso_unrestricted"
    job_dir = store.root / "agent_model_jobs" / job_id
    job_dir.mkdir(parents=True)
    manifest = make_manifest(job_id, tmp_path, [{"id": "part_a", "centerYUp": [0.0, 0.5, 0.0]}])
    decision = component_contracts.decide_parallel_mode(manifest, job_mode_override="parallel")
    state = component_parallel.init_parallel_state(job_dir, manifest, decision=decision, concurrency=2)

    for unrestricted in ("cursor", "opencode", "qwen", "custom"):
        with pytest.raises(Problem) as err:
            component_parallel.run_components_parallel(
                store,
                job_id=job_id,
                job_dir=job_dir,
                manifest=manifest,
                state=state,
                cli_name=unrestricted,
                cli_exe=sys.executable,
            )
        assert err.value.code == "AGENT_CLI_UNRESTRICTED"
