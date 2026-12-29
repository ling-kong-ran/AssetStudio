from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from core_daemon.workflow import procs
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.timing import loops, report


def test_nested_loops_do_not_count_forward_steps_repeated_waits_or_unrelated_runs():
    def step(name, to, *routes):
        return SimpleNamespace(id=name, label=name.upper(), next=to, routes=routes)

    graphs = {"g": SimpleNamespace(nodes=[step("a", "b"), step("b", "c"),
                                          step("c", "d", "b"), step("d", None, "a")])}
    events = []
    for run, path in [("left", "abcb"), ("right", "bc"), ("left", "cbd"), ("right", "d"),
                      ("other", "abcdabcda"), ("jumper", "aba")]:
        for name in path:
            for kind in ("node_start", "node_start", "node_done"):
                events.append({"run_id": run, "graph": "g", "node_id": name, "kind": kind})
    found = loops(graphs, events)
    assert [(e["from"], e["to"], e["count"]) for e in found] == [("c", "b", 2), ("d", "a", 2)]
    assert (found[0]["fromLabel"], found[0]["toLabel"]) == ("C", "B")


def _state(owner, ts, status):
    return dict(run_id=owner, ts=ts, kind="run_status", status=status)


def _op(owner, start, seconds, activity, ok=True):
    return dict(run_id=owner, ts=start + seconds, kind="activity", activity=activity, start=start, seconds=seconds, ok=ok)


def _job(name, start, end=None):
    return dict(run_id=name, created_at=start, finished_at=end)


def _tool(owner, ts, ok, seconds=None):
    return dict(run_id=owner, ts=ts, kind="tool", name="same", ok=ok, seconds=seconds)


def test_wall_clock_does_not_add_overlapping_work_and_excludes_human_wait_while_busy():
    runs = [_job("r", 0, 60), _job("x", 7, 36), _job("y", 7, 38)]
    events = [
        _state("r", 2, "running"), _state("r", 7, "waiting_children"), _state("x", 8, "running"),
        _state("y", 12, "running"), _op("y", 13, 1, "renderQueue"), _op("y", 14, 6, "render"),
        _op("x", 8, 16, "agent"), _state("x", 24, "waiting_human"),
        _op("y", 14, 16, "agent"), _op("y", 31, 1, "channel", False), _op("y", 32, 1, "backoff"),
        _op("y", 33, 2, "channel"), _op("y", 33, 2, "retry"),
        _state("x", 35, "running"), _state("x", 36, "completed"), _state("y", 38, "completed"),
        _state("r", 38, "queued"), _state("r", 39, "running"), _state("r", 40, "waiting_human"),
        _state("r", 45, "running"), _state("r", 47, "interrupted"), _state("r", 55, "running"),
    ]
    got = report("r", runs, events, 800)
    assert got["elapsed"] == 60
    assert got["peakWorkers"] == got["peakSessions"] == 2
    assert got["seconds"] == dict(running=43, queued=4, waiting_human=5, other=8, parallel=13, parallelSessions=10)
    assert got["activities"]["agent"] == dict(seconds=22, count=2, failed=0)
    assert got["activities"]["channel"] == dict(seconds=3, count=2, failed=1)
    assert got["activities"]["retry"]["seconds"] == 2
    assert got["sessionsAlone"] == 18
    assert got["unmatched"] == 0


def test_stream_duration_beats_buffered_timestamps_and_open_tools_do_not_leak_across_attempts():
    rows = [_state("root", 1, "running"), _tool("root", 8, None), _tool("root", 8, True, 4.1),
            _tool("root", 9, None), _state("root", 11, "interrupted"), _state("root", 20, "running"),
            _tool("root", 23, False), _tool("root", 24, None), _tool("root", 26, False)]
    got = report("root", [_job("root", 0)], rows, 30)
    assert got["seconds"]["other"] == 9
    assert got["activities"] == {"tool": {"seconds": pytest.approx(6.1), "count": 2, "failed": 1}}
    assert got["unmatched"] == 2
    assert got["sessionsAlone"] is None


def test_component_timing_uses_stored_links_even_for_cross_workshop_runs(tmp_path):
    records = Records(SimpleNamespace(root=tmp_path))
    runtime = SimpleNamespace(_need=records.run, records=records)
    for key, parent, domain, activity in [
        ("r", None, "vfx", "agent"), ("body", "r", "model_3d", "channel"),
        ("unrelated-id", "body", "model_3d", "render"), ("body:other", "r", "vfx", "agent"),
    ]:
        item = records.create_run(run_id=key, root_run_id="r", parent_run_id=parent, domain=domain,
                                  workflow_id=domain + ".standard", workflow_version=1)
        records.add_event(key, "r", "make", "activity",
                          dict(activity=activity, start=item["created_at"], seconds=0.001, ok=True))
    by_part = WorkflowRuntime.timing(runtime, "body")
    assert set(by_part["activities"]) == {"channel", "render"}
    assert WorkflowRuntime.timing(runtime, "r")["activities"]["agent"]["count"] == 2
    assert set(WorkflowRuntime.timing(runtime, "body:other")["activities"]) == {"agent"}


def test_activity_uses_real_worker_context_and_omits_logs_and_contents(tmp_path):
    records = Records(SimpleNamespace(root=tmp_path))
    records.create_run(run_id="r", workflow_id="vfx.standard", domain="vfx", workflow_version=1)
    records.add_event("r", "r", "n", "log", {"text": "not for the clocks"})
    records.add_event("r", "r", "n", "tool", {"name": "test", "ok": True, "text": "private"})
    seen = []
    def emit(kind, data):
        seen.append((kind, data))
        records.add_event("r", "r", "n", kind, data)

    @procs.span("render")
    def render():
        raise RuntimeError("private")

    with procs.bind(records, "r", lambda: "n", stop=threading.Event(), emit=emit):
        with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError):
            pool.submit(procs.carried(render)).result()
    with pytest.raises(RuntimeError):
        render()
    runs, events = records.activity_events("r")
    assert len(runs) == len(seen) == 1
    assert [r["kind"] for r in events] == ["tool", "activity"]
    assert "private" not in str(list(map(dict, events)))
    assert seen[0][1]["ok"] is False
    assert set(seen[0][1]) == {"activity", "ok", "start", "seconds"}
    assert seen[0][1]["seconds"] >= 0
    assert records.timing_events("r")[1] == []
