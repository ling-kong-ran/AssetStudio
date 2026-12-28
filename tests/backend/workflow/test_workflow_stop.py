"""A stop is a stop, never a result: what runs below a step ends with its run, and nothing on the way takes that for a finding."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import workflow_fixture as fx
from glb_fixture import sample_glb
from limits_fixture import changed
from stage_quality_helpers import write_glb_parts
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon import (
    bake_backend, collider_decomp, engine_lods, engine_place, joints, live_turns, mesh_clearance, production, reference_jobs, run_program,
    scene_compose, scenes, shared_files,
)
from core_daemon.quality_render import load_scene
from core_daemon.store import Problem, Store
from core_daemon.workflow import procs
from core_daemon.workflow.model3d import delivery_checks, game_surface
from core_daemon.workflow.records import Records
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import Cancelled
from places import ROOT


@pytest.fixture
def stop(tmp_path_factory):
    """The stop of a run in whose step this test stands."""
    event = threading.Event()
    records = Records(Store(tmp_path_factory.mktemp("run")))
    with procs.bind(records, "run", lambda: "step", stop=event):
        yield event


def _python(source: str, cwd: Path, **options):
    return run_program.run([sys.executable, "-c", source], cwd=cwd, **{"timeout": 30, **options})


# ------------------------------------------------------------ a program of a run


def test_a_stopped_run_starts_no_program(stop, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_options: pytest.fail("started"))
    stop.set()
    with pytest.raises(Cancelled):
        _python("pass", tmp_path)


@pytest.mark.parametrize("after", ["time.sleep(60)", "sys.exit(9)"], ids=["is ended", "was ended by another hand"])
def test_a_program_that_ends_by_the_stop_has_no_result(stop, tmp_path, after):
    began = time.monotonic()
    with pytest.raises(Cancelled):
        _python(f"import sys, time\nprint('up', flush=True)\ntime.sleep(0.3)\n{after}", tmp_path, on_stdout_line=lambda _: stop.set())
    assert time.monotonic() - began < 15


def test_a_caller_with_a_stop_of_its_own_gets_what_the_program_said(stop, tmp_path):
    own = threading.Event()
    stop.set()
    code, out, _, timed_out = _python("import time\nprint('up', flush=True)\ntime.sleep(60)", tmp_path, cancel_event=own,
                                      on_stdout_line=lambda _: own.set())
    assert code != 0 and out.strip() == b"up" and not timed_out


def test_outside_of_a_run_nothing_stops_a_program(tmp_path):
    assert procs.stop_event() is None
    procs.log("nobody reads this")
    assert _python("import sys\nsys.exit(9)", tmp_path)[0] == 9


def test_a_stop_noticed_while_reading_the_output_ends_the_program(tmp_path):
    def noticed(_line: str) -> None:
        raise Cancelled("going on elsewhere")

    with pytest.raises(Cancelled, match="going on elsewhere"):
        _python("print('up', flush=True)\nimport time\ntime.sleep(3)", tmp_path, on_stdout_line=noticed)


def test_a_program_that_leaves_another_one_behind_is_done_when_it_ends_itself(tmp_path):
    """Like an editor on Windows and its crash reporter, which holds what the editor wrote into."""
    behind = f"import subprocess, sys\nsubprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(8)'])\n"
    source = behind + "sys.stderr.write('a warning, ')\nsys.stderr.flush()\nsys.stdout.write('the end')\nsys.stdout.flush()\nsys.exit(3)"
    assert _python(source, tmp_path, output_to_file=True) == (3, b"a warning, the end", b"", False)
    assert _python("print('x' * 100, end='y')", tmp_path, output_to_file=True, max_output_bytes=3)[1] == b"xxy"
    with pytest.raises(ValueError):
        _python("pass", tmp_path, output_to_file=True, on_stdout_line=print)


def test_a_game_editor_ends_with_its_run_and_says_why_it_failed(stop, tmp_path):
    def editor(source):
        return engine_place.run([sys.executable, "-c", source], env={**os.environ, "SEEN": "in the project"})

    assert editor("import os; print(os.environ['SEEN'])").strip() == "in the project"
    for status, said, source, seconds in ((502, "no such scene", "import sys; sys.exit('no such scene')", 30),
                                          (504, "游戏引擎", "import time; time.sleep(60)", 1)):
        with changed(tmp_path, wait__engine=seconds / 60), pytest.raises(Problem, match=said) as failed:
            editor(source)
        assert failed.value.status == status
    with pytest.raises(Problem) as absent:
        engine_place.run([str(tmp_path / "no-editor")])
    assert absent.value.status == 503
    threading.Timer(.5, stop.set).start()
    began = time.monotonic()
    with pytest.raises(Cancelled):
        editor("import time; time.sleep(60)")
    assert time.monotonic() - began < 15


def test_a_stop_while_the_graphics_card_is_asked_is_not_remembered_as_a_full_card(stop, monkeypatch):
    monkeypatch.setattr(bake_backend, "_probe", None)
    stop.set()
    with pytest.raises(Cancelled):
        bake_backend.nvidia_free_bytes()
    stop.clear()
    monkeypatch.setattr(run_program, "run", lambda *_args, **_options: (0, b"900\n700\n", b"", False))
    assert bake_backend.nvidia_free_bytes() == 700 * 1024**2


# ------------------------------------------------------------ steps


def test_a_step_that_forgives_every_failure_does_not_forgive_a_stop(rt, counter, tmp_path):
    findings: list[str] = []

    def forgiving(_run_id: str) -> None:
        try:
            _python("import time\ntime.sleep(60)", tmp_path, timeout=120)
        except Exception as exc:
            findings.append(str(exc))

    fx.hooks["assemble"] = forgiving
    run_id = rt.start("demo.standard", {})["run_id"]
    wait_for(lambda: rt.records.procs())
    rt.cancel(run_id)
    finish(rt, run_id, "cancelled")
    wait_for(lambda: run_id not in rt._active)
    assert findings == [] and not rt.records.procs()
    fx.hooks.clear()
    rt.recover(run_id)
    finish(rt, run_id)
    assert fx.node_counts(counter)["assemble"] == 2  # nothing was saved for it, so it ran again


def test_a_line_from_below_a_step_stands_in_the_log_of_the_run(rt):
    fx.hooks["assemble"] = lambda _run_id: procs.log("starting it once more")
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    assert [(e["nodeId"], e["payload"]["text"]) for e in rt.events(run_id, 0, 1000) if e["kind"] == "log"] == \
        [("assemble", "starting it once more")]


def test_tool_pictures_travel_with_the_run_without_publishing_local_paths(rt, tmp_path):
    picture = tmp_path / "source.png"
    picture.write_bytes(b"just these bytes")
    fx.hooks["assemble"] = lambda _run_id: procs.log("made", picture=picture)
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    result, = [e for e in rt.events(run_id, 0, 1000) if e["kind"] == "log"]
    assert result["nodeId"] == "assemble" and result["payload"]["text"] == "made"
    ref = result["payload"]["picture"]
    assert ref.startswith("refs/") and str(tmp_path) not in ref
    assert (rt.tree_dir(run_id) / ref).read_bytes() == picture.read_bytes()
    assert rt.records.progress_pictures(run_id, result["seq"] - 1) == []
    assert rt.detail(run_id)["progressPictures"] == [{"seq": result["seq"], "runId": run_id, "src": ref, "label": "made"}]


def _step_beside_a_run(rt, tmp_path):
    """`run_step` with a program that does not end by itself, in a thread as a request has it; returns how it ended."""
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    ended: list[BaseException] = []

    def ask() -> None:
        try:
            rt.run_step(run_id, "deliver", lambda: _python("import time\ntime.sleep(60)", tmp_path, timeout=120))
        except BaseException as exc:
            ended.append(exc)

    thread = threading.Thread(target=ask)
    thread.start()
    wait_for(lambda: rt.records.procs())
    return run_id, thread, ended


@pytest.mark.parametrize("by", ["cancel", "close"])
def test_a_step_beside_the_graph_answers_that_it_was_stopped(rt, tmp_path, by):
    run_id, thread, ended = _step_beside_a_run(rt, tmp_path)
    rt.cancel(run_id) if by == "cancel" else rt.close()
    thread.join(15)
    ((stopped,)) = ended
    assert isinstance(stopped, Problem) and (stopped.status, str(stopped), stopped.code) == (409, "任务已取消", "TURN_CANCELLED")


def test_a_worker_outlives_whatever_its_work_raises(tmp_path):
    def out() -> None:
        raise Cancelled()

    runtime, done = WorkflowRuntime(Store(tmp_path / "store"), workers=1), threading.Event()
    try:
        runtime._submit(out, "tree")
        runtime._submit(done.set, "tree")
        assert done.wait(5)
    finally:
        runtime.close()


def test_a_stop_outside_a_step_leaves_no_run_that_counts_as_worked_on(rt, monkeypatch):
    def out(_run_id, _job) -> None:
        raise Cancelled()

    with monkeypatch.context() as patch:
        patch.setattr(rt, "_run_job", out)
        run_id = rt.start("demo.standard", {})["run_id"]
        finish(rt, run_id, "failed")
        wait_for(lambda: run_id not in rt._active)
    rt.recover(run_id)
    finish(rt, run_id)


def test_going_back_that_is_broken_off_leaves_the_run_as_it_was(rt, monkeypatch):
    run_id = rt.start("demo.standard", {})["run_id"]
    before = finish(rt, run_id)
    wait_for(lambda: run_id not in rt._active)
    graph = rt._graph(before)

    def out(*_args, **_options):
        raise Cancelled()

    monkeypatch.setattr(type(graph), "update_state", out)
    with pytest.raises(Cancelled):
        rt.rollback(run_id, node_id="assemble")
    after = rt.records.run(run_id)
    assert (after["status"], after["finished_at"]) == ("completed", before["finished_at"])


# ------------------------------------------------------------ threads a step starts


def test_programs_of_parallel_bakes_belong_to_the_run(stop):
    seen = []

    def project(entry):
        seen.append(procs.stop_event())
        return entry[1], {}

    rows = {key: {"side": 64, "triangles": 10} for key in ("a", "b")}
    game_surface._run_projections([(0, "a"), (1, "b")], rows, project, lambda: None)
    assert seen == [stop, stop]


def test_work_that_two_share_is_stopped_for_both():
    began = []

    def job():
        began.append(1)
        raise Cancelled("stopped")

    read = delivery_checks.once(job)
    for _ in range(2):
        with pytest.raises(Cancelled, match="stopped"):
            read()
    assert began == [1]


# ------------------------------------------------------------ records and files on the way


def test_an_agent_turn_that_is_stopped_is_closed_as_stopped(tmp_path):
    store = Store(tmp_path / "library")
    turn, cancel = live_turns.create("make it", store=store, scope="vfx", cli="codex")

    def work():
        raise Cancelled()

    with pytest.raises(Cancelled):
        live_turns.carry_out(turn["id"], cancel, work)
    closed = live_turns.get(turn["id"], store=store)
    assert (closed["status"], closed["error"]) == ("cancelled", "任务已取消")


def test_the_queue_of_background_jobs_outlives_a_stop(stop, tmp_path):
    manager = production.ProductionJobManager(Store(tmp_path / "library"))
    try:
        def stopped():
            stop.set()
            return _python("pass", tmp_path)

        first = manager.submit("bake", stopped)
        record = wait_for(lambda: (r := manager._read_job_raw(first)) and r["status"] == "failed" and r)
        assert (record["error"], record["errorCode"]) == ("任务已取消", "TURN_CANCELLED")
        second = manager.submit("bake", lambda: {"id": "made"})
        assert wait_for(lambda: (r := manager._read_job_raw(second)) and r["status"] == "succeeded" and r)["asset"] == {"id": "made"}
    finally:
        manager._stop_event.set()


def test_a_reference_job_that_is_stopped_does_not_stay_under_way(tmp_path, monkeypatch):
    store = Store(tmp_path / "library")
    job = {"id": "r3d_" + "a" * 12, "stage": "preparing", "name": "Crate"}
    reference_jobs._job_dir(store, job["id"]).mkdir(parents=True)
    reference_jobs._write(store, job)

    def out(*_args):
        raise Cancelled()

    monkeypatch.setattr(reference_jobs, "_prepare_views", out)
    with pytest.raises(Cancelled):
        reference_jobs._run(store, job["id"])
    left = reference_jobs._read(reference_jobs._job_dir(store, job["id"]))
    assert (left["stage"], left["error"], left["errorCode"]) == ("failed", "任务已取消", "TURN_CANCELLED")


def test_half_a_scene_and_half_a_record_are_removed(tmp_path, monkeypatch):
    store = Store(tmp_path / "library")
    (tmp_path / "sign.glb").write_bytes(sample_glb())
    actor = {"id": "one", "assetId": store.import_path(tmp_path / "sign.glb")["id"]}

    def out(*_args, **_options):
        raise Cancelled()

    monkeypatch.setattr(scenes, "save_scene", out)
    with pytest.raises(Cancelled):
        scene_compose.compose_scene(store, {"actors": [actor]}, name="Yard")
    assert not list((store.root / "exports" / "scenes").iterdir())
    monkeypatch.setattr(shared_files, "replace", out)
    with pytest.raises(Cancelled):
        production._atomic_write_json(tmp_path / "records" / "a.json", {})
    assert not list((tmp_path / "records").iterdir())


def test_clean_up_that_hands_the_failure_on_also_runs_on_a_stop():
    """`except Exception:` with a bare `raise` cleans up after a failure only: a stop passes it by. Write `except BaseException:`."""
    found = []
    for path in (ROOT / "core_daemon").rglob("*.py"):
        if path.parent.name == "scripts":  # they run inside Blender, where a stop ends the process
            continue
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)) if "except Exception:" in source else ():
            if (isinstance(node, ast.ExceptHandler) and node.name is None and isinstance(node.type, ast.Name)
                    and node.type.id == "Exception" and any(isinstance(line, ast.Raise) and line.exc is None for line in node.body)):
                found.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert found == []


# ---------------------------------------------------------------- long calculations


def ring(tmp_path):
    """A ring needs many cuts to be covered by convex pieces."""
    around, across = np.meshgrid(np.arange(40), np.arange(12), indexing="ij")
    a, b = around * np.pi / 20, across * np.pi / 6
    points = np.stack([(1 + 0.3 * np.cos(b)) * np.cos(a), (1 + 0.3 * np.cos(b)) * np.sin(a), 0.3 * np.sin(b)], -1).reshape(-1, 3)
    at = lambda i, j: (i % 40) * 12 + j % 12  # noqa: E731
    corners = [at(around, across), at(around + 1, across), at(around + 1, across + 1), at(around, across + 1)]
    faces = np.concatenate([np.stack([corners[i] for i in half], -1).reshape(-1, 3) for half in ((0, 1, 2), (0, 2, 3))])
    return points, faces


def colliders(tmp_path):
    points, faces = ring(tmp_path)
    collider_decomp.build_model_colliders([{"nodeIndex": 0, "name": "Ring", "localPoints": points, "faces": faces, "worldMatrix": np.eye(4)}])


def parts(tmp_path):
    points, faces = ring(tmp_path)
    return write_glb_parts(tmp_path / "ring.glb", [
        {"name": name, "positions": (points + [0, 0, up]).astype(np.float32), "faces": faces.astype(np.uint32)}
        for name, up in (("Base", 0.0), ("Lid", 0.7))])


def lods(tmp_path):
    engine_lods.build_engine_lods(parts(tmp_path), tmp_path / "lods", budget=900, include_colliders=False)


def clearance(tmp_path):
    owners: list[str] = []
    mesh_clearance.measure(load_scene(parts(tmp_path), owners=owners)[0], owners)


def motion(tmp_path):
    spec = {"Lid": {"type": "hinge", "axis": [0, 1, 0], "origin": [0, 0, 0.4], "range": [0, 90], "parent": "Base"}}
    joints.check(parts(tmp_path), joints.declare(spec, {"Base", "Lid"}))


@pytest.mark.parametrize("calculate, looks", [(colliders, 20), (lods, 3), (clearance, 1), (motion, 3)])
def test_a_long_calculation_ends_with_its_run(tmp_path, calculate, looks):
    calculate(tmp_path)  # on its own nothing stops it
    seen = []

    class Stop(threading.Event):
        def is_set(self):
            seen.append(1)
            return len(seen) >= looks

    with procs.bind(None, "run", lambda: "node", stop=Stop()), pytest.raises(Cancelled):
        calculate(tmp_path)
    assert len(seen) == looks
