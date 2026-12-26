"""Component runs side by side: how many at once, what each run may see, and cancelling the whole job."""
from __future__ import annotations

import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import agent_files, component_parallel
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO
from core_daemon.store import Problem, Store

from _component_parallel_helpers import ParallelJob
from limits_fixture import changed


def _parts(count: int) -> list[dict]:
    return [
        {
            "id": f"comp_{i}",
            "description": f"PRIVATE_BLUEPRINT_{i}",
            "details": [f"UNIQUE_DETAIL_{i}"],
            "centerYUp": [i * 0.6, 0.5, 0.0],
        }
        for i in range(count)
    ]


def _max_overlap(job: ParallelJob) -> int:
    ends = {e["component_id"]: e["ts"] for e in job.events("component_end")}
    intervals = sorted((e["ts"], ends[e["component_id"]]) for e in job.events("component_start"))
    # Sample slightly after start so sub-millisecond boundary jitter doesn't miscount
    return max(sum(a <= start + 0.05 < b for a, b in intervals) for start, _ in intervals)


@pytest.mark.parametrize("limit, parts", [(1, 3), (2, 5)], ids=["serial", "two_at_once"])
def test_concurrency_limit_queues_the_rest(tmp_path: Path, limit: int, parts: int) -> None:
    job = ParallelJob(tmp_path, _parts(parts), sleep_s=0.35)
    with changed(tmp_path, together__agents=limit):
        rows = job.run_components()

    assert all(row["state"] == "done" for row in rows.values())
    assert job.state["runningCount"] == 0
    started = [e["component_id"] for e in job.events("component_start")]
    assert sorted(started) == list(rows)
    assert _max_overlap(job) == limit
    if limit == 1:
        assert started == list(rows)


def test_each_run_receives_only_its_own_contract_and_workdir(tmp_path: Path) -> None:
    job = ParallelJob(tmp_path, _parts(4))
    rows = job.run_components()

    assert all(row["state"] == "done" for row in rows.values())
    starts = job.events("component_start")
    assert len({s["cwd"] for s in starts}) == len(starts) == 4
    for s in starts:
        cid, cwd = s["component_id"], Path(s["cwd"]).resolve()
        assert cwd.is_relative_to(agent_files.scratch_root(job.store).resolve())
        # The scratch dir is deleted before the component is marked done.
        assert not cwd.exists()
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(s["mcp_url"]).query)
        assert qs["run"] == ["app"] and qs["workdir"] == [str(cwd)]
        # Its own contract without host paths, and nothing of the siblings.
        assert s["contract"]["id"] == cid and "sourceSheetPath" not in s["contract"]
        assert {"contract.json", "sheet.png"} <= set(s["files"])
        for i in range(4):
            if f"comp_{i}" != cid:
                assert f"PRIVATE_BLUEPRINT_{i}" not in s["instruction"]
                assert f"UNIQUE_DETAIL_{i}" not in s["instruction"]
                assert not {f"comp_{i}.json", f"comp_{i}.glb"} & set(s["files"])


def test_a_run_cannot_name_a_file_in_a_siblings_scratch_dir(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    own, sibling = (agent_files.make_scratch_dir(store, prefix) for prefix in ("comp_a_", "comp_b_"))
    token = MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "model_3d",
                                 "appRun": True, "workDir": str(own)})
    try:
        for name, field in (("build.py", "script_path"), ("sheet.png", "image_path")):
            (sibling / name).write_bytes(b"x")
            with pytest.raises(Problem) as err:
                agent_files.confine(store, sibling / name, field, assets=True)
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    finally:
        MCP_CLIENT_INFO.reset(token)


@pytest.mark.parametrize("cli_name", ["cursor", "opencode", "qwen", "custom"])
def test_unrestricted_cli_refused_unless_explicitly_allowed(tmp_path: Path, cli_name: str) -> None:
    job = ParallelJob(tmp_path, _parts(1))
    programs.save_cli_settings(job.store, custom_cli_command=sys.executable)
    with pytest.raises(Problem) as err:
        job.run_components(cli_name=cli_name)
    assert err.value.code == "AGENT_CLI_UNRESTRICTED"
    assert not job.events("component_start")


def test_cancel_stops_active_runs_and_never_starts_queued_ones(tmp_path: Path) -> None:
    job = ParallelJob(tmp_path, _parts(4), sleep_s=15.0)
    job.write_job_json()
    with changed(tmp_path, together__agents=2):
        worker = threading.Thread(target=job.run_components, daemon=True)
        worker.start()
        deadline = time.monotonic() + 8.0
        while len(job.events("component_start")) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)

    with TestClient(create_app(job.store, "tok")) as client:
        resp = client.post(
            f"/production/agent-model/jobs/{job.id}/cancel", headers={"Authorization": "Bearer tok"}
        )
    assert resp.status_code == 200
    assert resp.json()["ok"] is True and resp.json()["job"]["stage"] == "cancelled"

    worker.join(timeout=8.0)
    assert not worker.is_alive()
    final = component_parallel.load_parallel_state(job.dir)
    assert final["stage"] == "cancelled" and final["runningCount"] == 0
    assert all(row["state"] == "cancelled" for row in final["components"].values())
    assert len(job.events("component_start")) == 2
