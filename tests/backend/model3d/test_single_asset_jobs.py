"""The sessions that go on with a single-concept job, and how the workshop lists both: a program that ends early, deleting while one
runs, and jobs nobody works on any more. What such a session does with the job itself is in test_single_asset.py."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import pytest
from PIL import Image

from core_daemon import live_turns, run_program, single_asset_jobs
from core_daemon.const import const
from core_daemon.store import Problem, Store

from other_programs import started_instead


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def picture(tmp_path: Path) -> Path:
    path = tmp_path / "concept.png"
    Image.new("RGB", (512, 512), (40, 80, 130)).save(path)
    return path


def _start(store: Store, picture: Path, *, run_async: bool = False) -> dict:
    return single_asset_jobs.start_job(store, ref_image_path=picture, single_quality="quick", name="Crate", run_async=run_async)


# --- running the CLI ---------------------------------------------------------------------


def test_a_program_that_ends_early_fails_the_job_with_the_end_of_its_log(store: Store, picture: Path, monkeypatch) -> None:
    def command(_text: str, folder: Path) -> list[str]:
        assert "Bearer" in (folder / "mcp_config.json").read_text(encoding="utf-8")
        return [sys.executable, "-c", "print('SIMULATED_CRASH_LINE_1'); print('SIMULATED_CRASH_LINE_2_TAIL'); raise SystemExit(2)"]

    started_instead(monkeypatch, "claude", command)
    job = _start(store, picture)
    assert job["stage"] == "failed"
    assert job["message"] == "agent 提前退出" and "exit 2" in job["error"] and "SIMULATED_CRASH_LINE_2_TAIL" in job["error"]
    folder = single_asset_jobs._job_dir(store, job["id"])
    assert not (folder / "mcp_config.json").exists()  # it holds the token

    log = folder / "agent.log"
    assert log.is_file()

    def denied(self, *_args, **_options):
        raise OSError("io denied")

    monkeypatch.setattr(Path, "read_text", denied)
    assert "unable to read" in single_asset_jobs._tail_log(log) and "io denied" in single_asset_jobs._tail_log(log)


def test_delete_running_job_terminates_subprocess(store: Store, picture: Path, tmp_path: Path, monkeypatch) -> None:
    started, over = tmp_path / "started", tmp_path / "over"
    script = tmp_path / "hangs.py"
    script.write_text(
        f"import pathlib, time\npathlib.Path({str(started)!r}).touch()\ntime.sleep(20)\npathlib.Path({str(over)!r}).touch()\n", encoding="utf-8")
    started_instead(monkeypatch, "claude", script)
    launches, run = [], run_program.run
    monkeypatch.setattr(run_program, "run", lambda *a, **kw: launches.append(run(*a, **kw)))

    jid = _start(store, picture, run_async=True)["id"]
    until = time.monotonic() + 30
    while not started.exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert started.exists()

    began = time.monotonic()
    assert single_asset_jobs.delete_job(store, jid)["ok"] is True and time.monotonic() - began < 15
    assert launches and not over.exists()  # the program was ended
    assert not (store.root / "agent_model_jobs" / jid).exists()
    assert not list(store.stage.glob("deleted_job_*"))


@pytest.mark.parametrize("stopped", [True, False])
def test_a_job_deleted_while_its_agent_ends_does_not_come_back(store: Store, picture: Path, monkeypatch, stopped: bool) -> None:
    job_id = f"am_{uuid.uuid4().hex[:12]}"
    folder = single_asset_jobs._job_dir(store, job_id)
    folder.mkdir(parents=True)
    shutil.copyfile(picture, folder / "reference.png")
    single_asset_jobs._write(store, {"id": job_id, "name": "Crate", "stage": "queued", "progress": 0, "singleQuality": "quick",
                                     "input": {"referenceFile": "reference.png"}, "createdAt": 1})

    def command(*_):
        if stopped:
            single_asset_jobs._CANCELLED.add(job_id)
        return [sys.executable, "-c", ""]

    started_instead(monkeypatch, "claude", command)
    read = single_asset_jobs._read_raw

    def deleted_after_reading(store_, id_):
        job = read(store_, id_)
        if job and job["stage"] == "launching":
            shutil.rmtree(folder)
        return job

    monkeypatch.setattr(single_asset_jobs, "_read_raw", deleted_after_reading)
    result = single_asset_jobs.launch(store, job_id, cli_name="claude")
    assert result == {"id": job_id, "stage": "cancelled"}
    assert not folder.exists()


@pytest.mark.parametrize("kind", ["agent job", "single asset"])
def test_a_job_whose_files_are_in_use_is_reported_and_stays_whole(store: Store, monkeypatch, kind: str) -> None:
    if kind == "agent job":
        jid, folder = "am_0123456789ab", store.root / "agent_model_jobs" / "am_0123456789ab"
    else:
        jid = "sa_" + "0" * 20
        folder = single_asset_jobs._single_assets_root(store) / jid
    folder.mkdir(parents=True)
    (folder / "job.json").write_text("{}", encoding="utf-8")
    (folder / "agent.log").write_text("still written to", encoding="utf-8")
    real = os.replace

    def busy(src, dst):
        if Path(src) == folder:
            raise PermissionError(13, "in use", str(src))
        real(src, dst)

    monkeypatch.setattr(single_asset_jobs.os, "replace", busy)
    monkeypatch.setitem(single_asset_jobs._delete_job_dir.__kwdefaults__, "wait_s", 0)
    with pytest.raises(Problem) as refused:
        single_asset_jobs.delete_job(store, jid)
    assert refused.value.status == 409 and refused.value.code == "JOB_FILES_IN_USE"
    assert sorted(p.name for p in folder.iterdir()) == ["agent.log", "job.json"]
    assert not list(store.stage.glob("deleted_job_*"))

    monkeypatch.setattr(single_asset_jobs.os, "replace", real)
    assert single_asset_jobs.delete_job(store, jid)["deleted"] == jid and not folder.exists()


# --- the list of jobs --------------------------------------------------------------------


def test_list_jobs_surfaces_single_asset_jobs_and_media(store: Store) -> None:
    sa_id = "sa_0123456789abcdef0123"
    sa_dir = store.exports / "single_assets" / sa_id
    (sa_dir / "v1").mkdir(parents=True)
    (sa_dir / "views").mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(sa_dir / "concept.png")
    Image.new("RGB", (64, 64), (50, 90, 120)).save(sa_dir / "v1" / "check.jpg")
    Image.new("RGB", (64, 64), (70, 110, 140)).save(sa_dir / "views" / "rulers.png")
    (sa_dir / "job.json").write_text(
        json.dumps({
            "id": sa_id,
            "name": "FrostBastion",
            "stage": "completed",
            "createdAt": time.time(),
            "revisions": [
                {
                    "revision": 1,
                    "sourceAsset": "glb-demo",
                    "check": {
                        "triangles": 12000,
                        "turnaround": {
                            "ready": True,
                            "meanMatch": 93.5,
                            "views": {"front": {"match": 92.0}, "top": {"match": 95.0}},
                        },
                    },
                }
            ],
            "delivery": {"asset": {"id": "glb-demo"}, "path": str(sa_dir / "lod0.glb"), "lods": [{"triangles": 12000}]},
        }),
        encoding="utf-8",
    )

    jobs = single_asset_jobs.list_jobs(store)
    found = next(j for j in jobs if j["id"] == sa_id)
    assert found["stage"] == "completed"
    assert found["assetId"] == "glb-demo"
    assert found["hasLog"] is False
    assert found["passed"] is True
    assert found["rounds"][0]["renderUrls"]["check"].endswith("v1__check.jpg")
    assert found["rounds"][0]["renderUrls"]["rulers"].endswith("views__rulers.png")
    assert single_asset_jobs.get_media_path(store, sa_id, "v1__check.jpg").is_file()
    assert single_asset_jobs.delete_job(store, sa_id)["deleted"] == sa_id
    assert not sa_dir.exists()


def _single_asset(store: Store, key: str, **record) -> Path:
    folder = store.exports / "single_assets" / key
    folder.mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(folder / "concept.png")
    record = {"id": key, "name": "Fortress", "stage": "planning", "revisions": [], "turnaround": {"status": "needed"}, **record}
    (folder / "job.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_a_job_nobody_works_on_any_more_ends_as_failed(store: Store) -> None:
    def stage(key: str) -> str:
        return single_asset_jobs.get_job(store, key)["stage"]

    idle = time.time() - (const("wait.outside_agent") + 30)

    # A session of the app: it ended with the app that ran it.
    job = {"id": "am_" + "a" * 12, "name": "Fortress", "stage": "launching", "input": {}, "createdAt": 1}
    single_asset_jobs._job_dir(store, job["id"]).mkdir(parents=True)
    single_asset_jobs._write(store, job)
    single_asset_jobs._LIVE.add(job["id"])
    assert stage(job["id"]) == "launching"
    single_asset_jobs._LIVE.discard(job["id"])
    assert stage(job["id"]) == "failed" and single_asset_jobs.get_job(store, job["id"])["error"]

    # A single asset: idle, but not while a live process holds it.
    key = "sa_" + "a" * 20
    folder = _single_asset(store, key)
    os.utime(folder / "job.json", (idle, idle))
    assert stage(key) == "failed"
    (folder / "active").write_text(str(os.getpid()), encoding="utf-8")
    assert stage(key) == "modeling"

    # One that belongs to a turn of the app goes on while that runs and ends with it.
    turn, _cancel = live_turns.create("build fortress", store=store, scope="model")
    linked = "sa_" + "b" * 20
    _single_asset(store, linked, turnId=turn["id"])
    assert stage(linked) == "modeling"
    live_turns.finish(turn["id"], status="failed", error="CLI timed out")
    assert stage(linked) == "failed"
