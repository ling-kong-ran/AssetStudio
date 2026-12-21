"""A turn that reads as completed has already lost its scratch directory (no race, no silent leftover)."""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from core_daemon import agent_cli
from core_daemon.store import Store


def _turn(store: Store):
    snap, _cancel = agent_cli.create_live_turn("make a thing", store=store, scope="model_3d", allocate_work_dir=True)
    work = store.root / "agent_turns" / snap["id"] / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "partial_state.txt").write_text("job file", encoding="utf-8")
    return snap["id"], work


def test_completed_is_never_visible_while_the_scratch_directory_is_still_there(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    tid, work = _turn(store)

    real = shutil.rmtree

    def slow_rmtree(path, *args, **kwargs):  # a busy machine: deleting takes a while
        time.sleep(0.4)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", slow_rmtree)
    finisher = threading.Thread(target=lambda: agent_cli.finish_live_turn(tid, status="completed", reply="done"))
    finisher.start()
    seen_completed_with_files = False
    while finisher.is_alive():
        cur = agent_cli.get_live_turn(tid, store=store)
        if cur and cur["status"] == "completed" and work.exists():
            seen_completed_with_files = True
        time.sleep(0.01)
    finisher.join()
    assert not seen_completed_with_files
    final = agent_cli.get_live_turn(tid, store=store)
    assert final["status"] == "completed" and not work.exists()
    assert (store.root / "agent_turns" / tid / "turn.json").is_file()


def test_a_failed_turn_keeps_its_directory_for_the_retry(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    tid, work = _turn(store)
    agent_cli.finish_live_turn(tid, status="failed", error="boom")
    assert (work / "partial_state.txt").is_file()


def test_a_directory_that_cannot_be_removed_stays_referenced_by_the_turn(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    tid, work = _turn(store)
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)  # something holds it open for good
    monkeypatch.setattr(time, "sleep", lambda s: None)
    agent_cli.finish_live_turn(tid, status="completed", reply="done")
    turn = agent_cli._LIVE_TURNS[tid]
    assert turn["workDir"] == str(work) and work.exists()  # not forgotten: the delete and clear paths still reach it
    monkeypatch.undo()
    assert agent_cli.delete_live_turn_record(store, tid) is True
    assert not work.exists()
