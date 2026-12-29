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


def test_clock_after_latest_return_counts_only_new_work_but_keeps_total_and_running_children():
    runs = [_job("r", 0, 90), _job("child", 50, 82)]
    events = [
        _state("r", 0, "running"), _op("r", 1, 10, "agent", False), _tool("r", 12, None),
        _state("r", 13, "waiting_human"), dict(kind="rollback", run_id="r", ts=20),
        _state("r", 22, "running"), _op("r", 25, 12, "agent"), _state("r", 50, "waiting_children"),
        _state("child", 50, "running"), _tool("child", 57, None), dict(kind="rollback", run_id="r", ts=60),
        _tool("child", 63, True), _op("child", 56, 10, "agent"),
        dict(kind="rollback", run_id="child", ts=70), _op("child", 72, 7, "agent"),
        _state("child", 82, "completed"), _state("r", 82, "waiting_human"),
    ]
    whole = report("r", iter(runs), iter(events), 100)
    assert whole["elapsed"] == 90 and whole["unmatched"] == 1
    assert whole["activities"]["agent"] == {"seconds": 39, "count": 4, "failed": 1}
    latest = whole["sinceRollback"]
    assert latest["elapsed"] == 30 and latest["unmatched"] == 0
    assert latest["seconds"]["running"] == 22 and latest["seconds"]["waiting_human"] == 8
    assert latest["activities"]["agent"] == {"seconds": 13, "count": 2, "failed": 0}
    assert latest["activities"]["tool"]["seconds"] == 3
    assert "sinceRollback" not in report("r", runs, [e for e in events if e["run_id"] != "r"], 100)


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


def test_step_counts_separate_completed_comparisons_from_actual_attempts_and_returns(tmp_path):
    records = Records(SimpleNamespace(root=tmp_path))
    runtime = SimpleNamespace(_need=records.run, records=records)
    root = records.create_run(run_id="r", workflow_id="model_3d.standard", domain="model_3d", workflow_version=1)
    records.add_event("r", "r", "compare", "node_done", {"seconds": 1})
    records.add_event("r", "r", None, "rollback", {})
    for _ in range(2):
        records.add_event("r", "r", "compare", "node_start", {})
    for ok in (False, True):
        records.add_event("r", "r", "compare", "activity",
                          dict(activity="agent", start=root["created_at"], seconds=0.001, ok=ok))
    records.add_event("r", "r", "compare", "node_done", {"seconds": 1})
    records.add_event("r", "r", "cached", "node_done", {"seconds": 0.1})
    spans = WorkflowRuntime.timing(runtime, "r")
    latest, cached = spans["sinceRollback"]["steps"]
    assert (latest["node"], latest["done"], latest["agent"]) == ("compare", 1, 2)
    assert (cached["node"], cached["done"], cached["agent"]) == ("cached", 1, 0)
    assert spans["steps"][0]["done"] == 2 and spans["steps"][0]["agent"] == 2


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
