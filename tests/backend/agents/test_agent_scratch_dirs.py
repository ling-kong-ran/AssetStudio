"""Agent working directories live in the app data directory; the old ones in the system temp directory are tidied once."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from links import link_folder
from core_daemon import agent_files, live_turns
from core_daemon.ai import agent
from core_daemon.store import Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def fake_tmp(tmp_path: Path, monkeypatch) -> Path:
    tmp = tmp_path / "systmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp))
    return tmp


def _old(path: Path, files: dict[str, str] | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name, text in (files or {}).items():
        (path / name).write_text(text, encoding="utf-8")
    stamp = time.time() - 5 * 3600
    for p in [path, *path.rglob("*")]:
        os.utime(p, (stamp, stamp))
    return path


def test_sessions_and_assistant_directories_are_created_in_the_data_directory(store: Store, fake_tmp: Path) -> None:
    entry = agent._conversation(store, "s1", "claude")
    work = Path(entry["workDir"])
    assert work.parent == (store.root / "agent_scratch") and work.name.startswith("assetstudio_session_")
    assert agent_files.make_scratch_dir(store, "assetstudio_assistant_").parent == store.root / "agent_scratch"
    assert not list(fake_tmp.iterdir())  # nothing in the system temp directory
    assert (store.root / "agent_scratch").resolve() in agent_files.work_roots(store)
    assert agent.reset_session("s1") and not work.exists()


def test_old_temp_directories_are_removed_once_and_only_ours(store: Store, fake_tmp: Path) -> None:
    mine = _old(fake_tmp / "assetstudio_session_abc", {"job.txt": "x"})
    plan = _old(fake_tmp / "assetstudio_cli_plan_zz")
    other = _old(fake_tmp / "somebody_elses_dir")
    similar = _old(fake_tmp / "assetstudio-session-abc")
    recent = fake_tmp / "assetstudio_assistant_new"
    recent.mkdir()
    a_file = fake_tmp / "assetstudio_session_file"
    a_file.write_text("not a directory", encoding="utf-8")

    report = agent_files.cleanup_legacy_temp_dirs(store, set())
    assert sorted(report["removed"]) == ["assetstudio_cli_plan_zz", "assetstudio_session_abc"]
    assert not mine.exists() and not plan.exists()
    assert other.exists() and similar.exists() and recent.exists()
    assert a_file.exists()
    assert any("plain directory" in s for s in report["skipped"]) and len(report["kept"]) == 1

    # One time only: a later directory with the old prefix is left alone.
    later = _old(fake_tmp / "assetstudio_session_later")
    assert agent_files.cleanup_legacy_temp_dirs(store, set()) == {"removed": [], "moved": [], "kept": [], "skipped": []}
    assert later.exists()


def test_a_link_in_an_old_temp_directory_is_removed_and_never_followed(store: Store, fake_tmp: Path, tmp_path: Path) -> None:
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "notes.txt").write_text("keep me", encoding="utf-8")
    holder = fake_tmp / "assetstudio_session_withlink"
    holder.mkdir()
    link_folder(holder / "escape", outside)
    itself = link_folder(fake_tmp / "assetstudio_session_link", outside)

    # The age of a link cannot be set everywhere, so everything counts as old enough.
    report = agent_files.cleanup_legacy_temp_dirs(store, set(), min_age_s=-60)
    assert report["removed"] == ["assetstudio_session_withlink"] and not holder.exists()
    assert [s.split(":")[0] for s in report["skipped"]] == ["assetstudio_session_link"] and itself.exists()
    assert (outside / "notes.txt").read_text(encoding="utf-8") == "keep me"


def _name_in_catalogue(store: Store, folder: Path) -> None:
    with store.write() as db:
        columns = list(db.execute("PRAGMA table_info(jobs)"))
        values = {"id": "j1", "body": json.dumps({"path": str(folder)})}
        values.update({row[1]: 0 if "INT" in row[2] or "REAL" in row[2] else "x"
                       for row in columns if row[3] and row[4] is None and row[1] not in values})
        db.execute(f"INSERT INTO jobs({', '.join(values)}) VALUES({', '.join('?' * len(values))})", tuple(values.values()))


def test_a_directory_the_store_still_points_at_is_moved_not_deleted(store: Store, fake_tmp: Path) -> None:
    named, logged, catalogued, unreferenced = (
        _old(fake_tmp / f"assetstudio_session_{name}", {"model.py": "print(1)"}) for name in ("named", "logged", "catalogued", "unreferenced"))
    # A tool result is JSON in a JSON file: a Windows path has its backslashes escaped twice there.
    for turn, record in (("turn_0123456789ab", {"workDir": str(named)}),
                         ("turn_0123456789ac", {"events": [{"text": json.dumps({"file": str(logged / "a.py")})}]})):
        folder = store.root / "agent_turns" / turn
        folder.mkdir(parents=True)
        (folder / "turn.json").write_text(json.dumps(record), encoding="utf-8")
    _name_in_catalogue(store, catalogued)

    report = agent_files.cleanup_legacy_temp_dirs(store, agent.session_folders())
    assert report["removed"] == [unreferenced.name] and not unreferenced.exists()
    moved = {entry.split(" -> ")[0]: entry for entry in report["moved"]}
    assert set(moved) == {named.name, logged.name, catalogued.name}
    assert "agent_turns/turn_0123456789ab/turn.json" in moved[named.name]
    for folder in (named, logged, catalogued):
        target = store.root / "agent_scratch" / f"legacy_{folder.name}"
        assert (target / "model.py").read_text(encoding="utf-8") == "print(1)" and not folder.exists()
    # The startup sweep does not touch what was moved.
    assert agent_files.sweep_stale_scratch_dirs(store, agent.session_folders()) == 0 and target.exists()


def test_a_record_that_cannot_be_read_counts_as_pointing_at_the_directory(store: Store, fake_tmp: Path, monkeypatch) -> None:
    folder = _old(fake_tmp / "assetstudio_session_unknown")
    record = store.root / "agent_turns" / "turn_0123456789ab" / "turn.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}", encoding="utf-8")
    real = Path.read_text

    def read(self, *args, **kwargs):
        if self == record:
            raise PermissionError("cannot read")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    report = agent_files.cleanup_legacy_temp_dirs(store, agent.session_folders())
    assert report["removed"] == [] and len(report["moved"]) == 1 and not folder.exists()


def test_a_task_left_by_a_crash_is_deleted_and_the_one_of_a_running_session_is_not(store: Store) -> None:
    """A program of the person's own gets its task as a file, and that may be the text of a paid workflow."""
    left, now = (store.root / "workflow_runs" / "run" / name / agent_files.TASK_FILE for name in ("before", "now"))
    for path, written in ((left, 100), (now, 300)):
        path.parent.mkdir(parents=True)
        path.write_text("the way of a paid workflow", encoding="utf-8")
        os.utime(path, (written, written))
    assert agent_files.forget_instructions(store, 200) == 1 and not left.exists() and now.exists()


def test_a_live_session_directory_is_kept(store: Store, fake_tmp: Path, monkeypatch) -> None:
    root = agent_files.scratch_root(store)
    in_temp, in_store = _old(fake_tmp / "assetstudio_session_live"), _old(root / "assetstudio_session_live")
    dead = _old(root / "assetstudio_session_dead")
    fresh = root / "assetstudio_assistant_fresh"
    fresh.mkdir()
    for index, work in enumerate((in_temp, in_store)):
        monkeypatch.setitem(agent._SESSIONS, f"live-{index}", {"cli": "claude", "workDir": str(work), "resumeId": None})
    report = agent_files.cleanup_legacy_temp_dirs(store, agent.session_folders())
    assert len(report["kept"]) == 1 and report["removed"] == [] and in_temp.exists()
    assert agent_files.sweep_stale_scratch_dirs(store, agent.session_folders()) == 1
    assert not dead.exists() and fresh.exists() and in_store.exists()


def test_a_session_that_cannot_be_written_goes_on_and_says_so_once(store: Store, monkeypatch) -> None:
    turn, _cancel = live_turns.create(scope="vfx", prompt="x", store=store)
    real = live_turns.os.replace

    def full(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(live_turns.os, "replace", full)
    for text in ("one", "two"):
        live_turns.append_event(turn["id"], "status", text)
    events = [e["text"] for e in live_turns.get(turn["id"], store=store)["events"]]
    assert "one" in events and "two" in events
    assert len([e for e in events if "No space left" in e]) == 1
    monkeypatch.setattr(live_turns.os, "replace", real)
    live_turns.append_event(turn["id"], "status", "three")
    saved = json.loads((store.root / "agent_turns" / turn["id"] / "turn.json").read_text(encoding="utf-8"))
    assert saved["events"][-1]["text"] == "three"
