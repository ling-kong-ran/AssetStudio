"""Job files are read by the panel and by MCP while a worker replaces them."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from core_daemon import damaged_files, reference_jobs, shared_files, single_asset, single_asset_jobs
from core_daemon.production import ProductionJobManager
from core_daemon.store import Problem, Store

TEXT = "x" * 40_000  # long enough for reads and writes to meet


def _reference(store):
    job = {"id": "r3d_" + "a" * 12, "stage": "completed", "note": TEXT}
    folder = reference_jobs._job_dir(store, job["id"])
    return folder / "job.json", lambda: reference_jobs._write(store, dict(job)), lambda: reference_jobs._read(folder)


def _agent(store):
    job = {"id": "am_" + "a" * 12, "stage": "completed", "note": TEXT}
    folder = single_asset_jobs._job_dir(store, job["id"])
    return folder / "job.json", lambda: single_asset_jobs._write(store, dict(job)), lambda: single_asset_jobs._read_raw(store, job["id"])


def _single(store):
    folder = single_asset._folder(store, "sa_" + "a" * 20)
    return folder / "job.json", lambda: single_asset._save(folder, {"id": folder.name, "note": TEXT}), lambda: single_asset._read(folder)


def _production(store):
    manager, key = ProductionJobManager(store), "a" * 32
    record = {"jobId": key, "status": "succeeded", "note": TEXT}
    return manager._job_file(key), lambda: manager._write_job_raw(key, dict(record)), lambda: manager._read_job_raw(key)


KINDS = {"reference": _reference, "agent": _agent, "single concept": _single, "production": _production}


@pytest.fixture(params=KINDS)
def job(request, tmp_path):
    store = Store(tmp_path / "library")
    path, write, read = KINDS[request.param](store)
    path.parent.mkdir(parents=True, exist_ok=True)
    write()
    return store, path, write, read


@pytest.mark.parametrize("job", ["agent", "production"], indirect=True)  # the other two write in one of these ways
def test_a_job_is_read_while_it_is_being_written(job):
    store, path, write, read = job
    end, wrong, done = time.time() + 1.5, [], {"write": 0, "read": 0, "list": 0}

    def work(name, step):
        try:
            while time.time() < end:
                step()
                done[name] += 1
                time.sleep(0.001)
        except Exception as exc:  # noqa: BLE001  (reported by the assertion)
            wrong.append(exc)

    def whole(value):
        assert value["note"] == TEXT

    steps = [("write", write), ("write", write), ("read", lambda: whole(read())),
             ("list", lambda: whole(damaged_files.read(store, path)))]
    threads = [threading.Thread(target=work, args=step) for step in steps]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert wrong == [] and all(done.values())
    assert damaged_files.listed(store) == []
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def _refuse(monkeypatch, path, times):
    """Opening or replacing `path` is denied this many times; everything else works."""
    monkeypatch.setattr(shared_files, "WAITS", (0, 0, 0))
    left, open_text, replace = [times], Path.read_text, os.replace

    def denied(target):
        if Path(target) == path and left[0]:
            left[0] -= 1
            raise PermissionError(13, "in use", str(target))

    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: denied(self) or open_text(self, *a, **k))
    monkeypatch.setattr(os, "replace", lambda source, target: denied(target) or replace(source, target))


def test_a_job_in_use_for_a_moment_is_neither_an_error_nor_a_damaged_record(job, monkeypatch):
    store, path, write, read = job
    for step in (write, read, lambda: damaged_files.read(store, path)):
        with monkeypatch.context() as patch:
            _refuse(patch, path, 3)
            result = step()
        assert step is write or result["note"] == TEXT
    assert damaged_files.listed(store) == []


def test_a_job_that_stays_in_use_is_reported_and_kept(job, monkeypatch):
    store, path, write, read = job
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        _refuse(patch, path, 99)
        for step in (read, write):
            with pytest.raises((PermissionError, Problem)):
                step()
        assert damaged_files.read(store, path) is None
        assert [row["path"] for row in damaged_files.listed(store)] == [str(path)]
    assert path.read_bytes() == before and [p.name for p in path.parent.iterdir()] == [path.name]
