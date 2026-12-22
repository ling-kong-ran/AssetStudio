"""Delivery into a Unity project: what the editor leaves behind must not turn a finished import into a failure, or block the next one."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from glb_fixture import sample_glb

from core_daemon import publish
from core_daemon.store import Problem, Store


class FakeUnity:
    """Stands in for the editor in batch mode: takes the job from the inbox, answers it, and keeps its log file open."""

    def __init__(self, project: Path) -> None:
        self.project, self.jobs, self.logs, self.dies = project, [], [], False

    def run(self, args, *, env=None, timeout=180):
        log = open(args[args.index("-logFile") + 1], "w", encoding="utf-8")  # closed by the test, long after the editor is gone
        self.logs.append(log)
        path = Path(env["ASSETSTUDIO_UNITY_JOB"])
        job = json.loads(path.read_text(encoding="utf-8"))
        self.jobs.append(job)
        if "prefab" in job:
            prefab = self.project / job["prefab"]
            assert not prefab.exists()
            prefab.write_text("made by the import", encoding="utf-8")
            for made in (prefab, prefab.with_suffix(".fbx")):
                made.with_name(made.name + ".meta").write_text("guid: 0", encoding="utf-8")
        if self.dies:
            raise Problem(504, "the editor took too long")
        path.with_name(path.name + ".result").write_text(json.dumps(
            {"guid": "0" * 32, "meshes": 1, "existingPrefab": "existing" in job}), encoding="utf-8")
        return ""


@pytest.fixture()
def unity(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "library")
    project = tmp_path / "game"
    (project / "ProjectSettings").mkdir(parents=True)
    (project / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 6000.0.1f1\n", encoding="utf-8")
    fake = FakeUnity(project)

    def convert(source, output, report, ident, **_):
        output.write_bytes(b"fbx of " + ident.encode())
        return {}

    monkeypatch.setattr(publish, "editor_path", lambda kind, store=None: str(tmp_path / "6000.0.1f1" / "Editor" / "Unity"))
    monkeypatch.setattr(publish, "blender_worker", convert)
    monkeypatch.setattr(publish, "run", fake.run)
    fake.store, fake.asset = store, store.import_bytes(sample_glb(), "crate.glb")["id"]
    yield fake
    for log in fake.logs:
        log.close()


def _receipts(store: Store) -> int:
    with store.write() as db:
        return db.execute("SELECT COUNT(*) FROM publications WHERE receipt IS NOT NULL").fetchone()[0]


def test_a_log_file_still_in_use_does_not_undo_a_finished_import(unity):
    done = publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert done["status"] == "succeeded" and _receipts(unity.store) == 1
    assert publish.publish(unity.store, unity.asset, "unity", unity.project)["reused"] is True
    assert len(unity.jobs) == 1


def test_the_reason_an_import_failed_is_not_replaced_by_the_cleanup(unity):
    unity.dies = True
    with pytest.raises(Problem) as failed:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert failed.value.status == 504 and "took too long" in str(failed.value)


def test_an_unconfirmed_import_is_checked_on_retry_and_never_written_again(unity):
    unity.dies = True
    with pytest.raises(Problem):
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    prefab = unity.project / unity.jobs[0]["prefab"]
    prefab.write_text("edited in the project since", encoding="utf-8")

    unity.dies = False
    done = publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert done["existingPrefab"] is True and _receipts(unity.store) == 1
    assert unity.jobs[1]["existing"] == unity.jobs[0]["prefab"] and "prefab" not in unity.jobs[1]
    assert prefab.read_text(encoding="utf-8") == "edited in the project since"


def test_a_prefab_without_our_model_next_to_it_is_not_taken_over(unity):
    folder = unity.project / "Assets" / "AssetStudioAssets" / unity.asset
    folder.mkdir(parents=True)
    (folder / "model.prefab").write_text("somebody else's", encoding="utf-8")
    with pytest.raises(Problem) as refused:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert refused.value.status == 409 and unity.jobs == []


def test_only_a_running_editor_counts_as_open(tmp_path: Path):
    assert publish._unity_has_open(tmp_path) is False
    lock = tmp_path / "Temp" / "UnityLockfile"
    lock.parent.mkdir()
    lock.touch()
    if os.name != "nt":
        assert publish._unity_has_open(tmp_path) is True
        return
    assert publish._unity_has_open(tmp_path) is False, "left behind by an editor that crashed or was stopped"
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.CreateFileW(str(lock), 0xC0000000, 0, None, 3, 0, None)  # shared with nobody, as Unity opens it
    try:
        assert publish._unity_has_open(tmp_path) is True
    finally:
        kernel32.CloseHandle(handle)


def test_a_receiver_script_changed_in_the_project_is_left_alone(unity):
    receiver = unity.project / "Assets" / "Editor" / "AssetStudioBridge.cs"
    receiver.parent.mkdir(parents=True)
    receiver.write_text("// the project's own changes", encoding="utf-8")
    with pytest.raises(Problem) as refused:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert refused.value.status == 409 and receiver.read_text(encoding="utf-8") == "// the project's own changes"
    current = hashlib.sha256((publish.bridge_scripts() / "unity" / "AssetStudioBridge.cs").read_bytes()).hexdigest()
    assert current not in Path(publish.__file__).read_text(encoding="utf-8"), "only earlier versions are listed for replacement"
