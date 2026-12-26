from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

import workflow_fixture as fx
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon import run_program
from core_daemon.store import Store
from core_daemon.workflow import procs
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import WorkflowRuntime

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]


@pytest.fixture
def sleepers():
    started: list[subprocess.Popen] = []
    yield started
    for proc in started:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def alive(pid: int) -> bool:
    return procs.creation_time(pid) is not None


def test_creation_time_identifies_the_process(sleepers):
    proc = subprocess.Popen(SLEEPER)
    sleepers.append(proc)
    created = wait_for(lambda: procs.creation_time(proc.pid))
    assert abs(created - time.time()) < 60 and procs.same_process(proc.pid, created)
    assert not procs.same_process(proc.pid, created + 1000)
    assert not procs.kill_tree(proc.pid, created + 1000) and proc.poll() is None
    assert procs.kill_tree(proc.pid, created)
    proc.wait(10)
    assert procs.creation_time(proc.pid) is None


def test_a_program_that_takes_a_moment_to_end_is_waited_for_and_not_killed_again(sleepers, monkeypatch):
    """On Windows Python takes a program that is killed twice for ended while it still holds its files."""
    proc, again = subprocess.Popen(SLEEPER), []
    sleepers.append(proc)
    end = proc.kill
    monkeypatch.setattr(procs, "end_tree", lambda pid: threading.Timer(0.3, end).start())
    monkeypatch.setattr(proc, "kill", lambda: again.append(proc.pid))
    run_program.kill_process_tree(proc)
    assert not again and not alive(proc.pid)


def test_cancel_kills_the_process_tree_and_recover_finishes(rt, monkeypatch, counter):
    monkeypatch.setenv("WF_SLOW_PROC", "60")
    run_id = rt.start("demo.standard", {})["run_id"]
    row = wait_for(lambda: rt.records.procs())[0]
    assert row["run_id"] == run_id and row["node_id"] == "grind" and alive(row["pid"])
    rt.cancel(run_id)
    wait_for(lambda: not alive(row["pid"]), 15)
    finish(rt, run_id, "cancelled")
    wait_for(lambda: rt.records.procs() == [])
    wait_for(lambda: run_id not in rt._active)
    monkeypatch.setenv("WF_SLOW_PROC", "0")
    rt.recover(run_id)
    finish(rt, run_id)
    counts = fx.node_counts(counter)
    assert counts["grind"] == 2 and counts["deliver"] == 1 and counts["collect"] == 1


def test_startup_leaves_what_this_backend_has_started_already(rt, sleepers):
    proc = subprocess.Popen(SLEEPER)
    sleepers.append(proc)
    wait_for(lambda: procs.creation_time(proc.pid))
    with procs.bind(rt.records, "r", lambda: "grind"), procs.track(proc, "blender"):
        rt.startup()
        assert proc.poll() is None and [row["pid"] for row in rt.records.procs()] == [proc.pid]
    assert rt.records.procs() == []


def test_startup_ends_a_leftover_process_but_not_a_reused_pid(rt, sleepers):
    leftover, reused = (subprocess.Popen(SLEEPER) for _ in range(2))
    sleepers.extend([leftover, reused])
    left_at = wait_for(lambda: procs.creation_time(leftover.pid))
    reused_at = wait_for(lambda: procs.creation_time(reused.pid))
    rt.records.add_proc(leftover.pid, left_at, "r", "grind", "blender")
    rt.records.add_proc(reused.pid, reused_at + 5000, "r", "grind", "blender")
    rt.startup()
    leftover.wait(15)
    assert reused.poll() is None and alive(reused.pid)
    assert rt.records.procs() == []


def test_second_backend_on_the_same_folder_leaves_the_first_alone(tmp_path, monkeypatch, sleepers):
    for name, value in (("WF_COUNTER", tmp_path / "c.log"), ("WF_PROVIDER", tmp_path / "p.log"),
                        ("WF_HOLD_DIR", tmp_path)):
        monkeypatch.setenv(name, str(value))
    first = fx.spawn_driver("start", tmp_path, {"WF_SLOW_PROC": "60"})
    sleepers.append(first)
    row = wait_for(lambda: Records(Store(tmp_path)).procs(), 60)[0]
    fx.register_demo()
    second = WorkflowRuntime(Store(tmp_path))
    try:
        second.startup()
        run_id = (tmp_path / "run_id.txt").read_text()
        assert second.records.run(run_id)["status"] == "running"
        assert alive(row["pid"]) and second.records.procs() != []
        fx.hard_kill(tmp_path, first)
        monkeypatch.delenv("WF_SLOW_PROC", raising=False)
        second.startup()
        wait_for(lambda: not alive(row["pid"]), 15)
        finish(second, run_id, timeout=60)
    finally:
        second.close()
        fx.registry.unregister(fx.WORKFLOW)


def test_startup_in_auto_mode_leaves_cancelled_and_failed_runs_alone(rt, monkeypatch, counter):
    """Only runs the last shutdown cut off are picked up again; what the person stopped or what failed stays put."""
    monkeypatch.setenv("WF_SLOW_PROC", "60")

    def ended_as(status: str) -> str:
        run_id = rt.start("demo.standard", {}, policy={"mode": "auto"})["run_id"]
        wait_for(lambda: any(row["run_id"] == run_id for row in rt.records.procs()))
        rt.cancel(run_id)
        wait_for(lambda: run_id not in rt._active and not rt.records.procs())
        rt.records.update_run(run_id, status=status)
        return run_id

    stopped, failed, cut_off = ended_as("cancelled"), ended_as("failed"), ended_as("interrupted")
    monkeypatch.setenv("WF_SLOW_PROC", "0")

    rt.startup()

    finish(rt, cut_off, timeout=60)
    assert rt.records.run(stopped)["status"] == "cancelled"
    assert rt.records.run(failed)["status"] == "failed"
    assert fx.node_counts(counter)["deliver"] == 1
