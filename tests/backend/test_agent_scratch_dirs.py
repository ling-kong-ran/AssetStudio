"""Agent working directories live in the app data directory; the old ones in the system temp directory are tidied once."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from links import link_folder
from core_daemon import agent_cli, agent_files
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


def _old(path: Path, hours: float = 5) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    stamp = time.time() - hours * 3600
    for p in [path, *path.rglob("*")]:
        os.utime(p, (stamp, stamp))
    return path


def test_sessions_and_assistant_directories_are_created_in_the_data_directory(store: Store, fake_tmp: Path) -> None:
    entry = agent_cli._get_or_create_session("s1", "claude", store)
    work = Path(entry["workDir"])
    assert work.parent == (store.root / "agent_scratch") and work.name.startswith("assetstudio_session_")
    assert agent_files.make_scratch_dir(store, "assetstudio_assistant_").parent == store.root / "agent_scratch"
    assert not list(fake_tmp.iterdir())  # nothing in the system temp directory
    assert (store.root / "agent_scratch").resolve() in agent_files.work_roots(store)
    assert agent_cli.reset_session("s1") and not work.exists()


def test_old_temp_directories_are_removed_once_and_only_ours(store: Store, fake_tmp: Path, tmp_path: Path) -> None:
    mine = fake_tmp / "assetstudio_session_abc"
    mine.mkdir()
    (mine / "job.txt").write_text("x", encoding="utf-8")
    _old(mine)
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


def test_a_directory_the_store_still_points_at_is_moved_not_deleted(store: Store, fake_tmp: Path) -> None:
    kept = fake_tmp / "assetstudio_session_ref"
    kept.mkdir()
    (kept / "model.py").write_text("print(1)", encoding="utf-8")
    _old(kept)
    unreferenced = _old(fake_tmp / "assetstudio_session_unref")
    turn = store.root / "agent_turns" / "turn_0123456789ab"
    turn.mkdir(parents=True)
    (turn / "turn.json").write_text(json.dumps({"workDir": str(kept)}), encoding="utf-8")

    report = agent_files.cleanup_legacy_temp_dirs(store, set())
    assert report["removed"] == ["assetstudio_session_unref"] and not unreferenced.exists()
    assert len(report["moved"]) == 1 and "agent_turns/turn_0123456789ab/turn.json" in report["moved"][0]
    moved = store.root / "agent_scratch" / "legacy_assetstudio_session_ref"
    assert (moved / "model.py").read_text(encoding="utf-8") == "print(1)" and not kept.exists()
    # The startup sweep does not touch what was moved.
    assert agent_files.sweep_stale_scratch_dirs(store, set()) == 0 and moved.exists()


def test_references_inside_nested_json_and_the_catalogue_count_too(store: Store, fake_tmp: Path) -> None:
    logged = _old(fake_tmp / "assetstudio_session_logged")
    catalogued = _old(fake_tmp / "assetstudio_cli_plan_catalogued")
    unrelated = _old(fake_tmp / "assetstudio_session_unrelated")
    turn = store.root / "agent_turns" / "turn_0123456789ab"
    turn.mkdir(parents=True)
    # A tool result is JSON in a JSON file: a Windows path has its backslashes escaped twice there.
    (turn / "turn.json").write_text(json.dumps({"events": [{"text": json.dumps({"file": str(logged / "a.py")})}]}), encoding="utf-8")
    with store.write() as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(jobs)")]
        values = {"id": "j1", "body": json.dumps({"path": str(catalogued)})}
        required = [row for row in db.execute("PRAGMA table_info(jobs)") if row[3] and row[4] is None and row[1] not in values]
        values.update({row[1]: 0 if "INT" in row[2] or "REAL" in row[2] else "x" for row in required})
        assert set(values) <= set(columns)
        db.execute(f"INSERT INTO jobs({', '.join(values)}) VALUES({', '.join('?' * len(values))})", tuple(values.values()))

    report = agent_files.cleanup_legacy_temp_dirs(store, set())
    assert report["removed"] == ["assetstudio_session_unrelated"] and not unrelated.exists()
    assert len(report["moved"]) == 2 and not logged.exists() and not catalogued.exists()
    assert (store.root / "agent_scratch" / "legacy_assetstudio_session_logged").is_dir()


def test_a_live_session_directory_is_kept(store: Store, fake_tmp: Path) -> None:
    live = _old(fake_tmp / "assetstudio_session_live")
    with agent_cli._SESSIONS_LOCK:
        agent_cli._SESSIONS["live-test"] = {"cli": "claude", "workDir": str(live), "resumeId": None}
    try:
        report = agent_files.cleanup_legacy_temp_dirs(store, agent_cli.session_folders())
    finally:
        with agent_cli._SESSIONS_LOCK:
            agent_cli._SESSIONS.pop("live-test", None)
    assert live.exists() and len(report["kept"]) == 1 and report["removed"] == []


def test_dry_run_changes_nothing(store: Store, fake_tmp: Path) -> None:
    old = _old(fake_tmp / "assetstudio_assistant_x")
    report = agent_files.cleanup_legacy_temp_dirs(store, set(), dry_run=True)
    assert report["removed"] == ["assetstudio_assistant_x"] and old.exists()
    assert not (store.root / ".legacy_agent_tmp_cleaned").exists()


def test_the_startup_sweep_drops_dead_sessions_but_not_fresh_or_live_ones(store: Store) -> None:
    root = agent_files.scratch_root(store)
    dead = _old(root / "assetstudio_session_dead")
    fresh = root / "assetstudio_assistant_fresh"
    fresh.mkdir()
    live = _old(root / "assetstudio_session_live")
    with agent_cli._SESSIONS_LOCK:
        agent_cli._SESSIONS["live-test2"] = {"cli": "claude", "workDir": str(live), "resumeId": None}
    try:
        assert agent_files.sweep_stale_scratch_dirs(store, agent_cli.session_folders()) == 1
    finally:
        with agent_cli._SESSIONS_LOCK:
            agent_cli._SESSIONS.pop("live-test2", None)
    assert not dead.exists() and fresh.exists() and live.exists()


def test_antigravity_gets_the_system_temp_directory_denied_unless_the_job_lives_in_it(tmp_path: Path, monkeypatch) -> None:
    fake = tmp_path / "systmp"
    fake.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake))
    outside_job = tmp_path / "data" / "agent_scratch" / "job"
    outside_job.mkdir(parents=True)
    denied = agent_cli._agy_deny_temp_dirs(outside_job)
    assert f"read_file({fake.resolve()})" in denied and f"write_file({fake.resolve()})" in denied
    inside_job = fake / "job"
    inside_job.mkdir()
    assert not [d for d in agent_cli._agy_deny_temp_dirs(inside_job) if str(fake.resolve()) in d]
