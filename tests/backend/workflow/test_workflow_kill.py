"""Real kills: the demo workflow runs in a separate process that is terminated without any cleanup, then a fresh
process does startup() and finishes the run."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

import workflow_fixture as fx
from workflow_fixture import wait_for

NORMAL = {"plan": 1, "spawn": 1, "assemble": 1, "submit": 1, "collect": 1, "grind": 1, "deliver": 1,
          "draw": 2, "check": 2, "fin": 2}
POINTS = (*fx.HOLD_POINTS, "wake")
RETURNS = ("claimed", "forked_1", "forked_2", "taken")


def env_for(root: Path, **extra: str) -> dict[str, str]:
    return {"WF_COUNTER": str(root / "counter.log"), "WF_PROVIDER": str(root / "provider.log"),
            "WF_HOLD_DIR": str(root), **extra}


def finish_in_new_process(root: Path, mode: str = "recover", *extra: str) -> dict:
    proc = fx.spawn_driver(mode, root, env_for(root), *extra)
    assert proc.wait(120) == 0
    return json.loads((root / "result.json").read_text())


@pytest.fixture(scope="module")
def baseline(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("baseline")
    digest = finish_in_new_process(root, "start")
    assert fx.node_counts(root / "counter.log") == NORMAL
    return digest


def one_part_done(root: Path) -> bool:
    with closing(sqlite3.connect(root / "workflows.db")) as db:
        return bool(db.execute("SELECT 1 FROM workflow_runs WHERE child_key IS NOT NULL AND status='completed'").fetchone())


def held_killed_and_recovered(point: str, root: Path) -> tuple[Path, dict]:
    """The driver is held at the point and killed there, then a fresh process recovers."""
    if point == "rollback":
        driver, marker = fx.spawn_driver("rollback", root, env_for(root), "assemble"), root / "assemble.held"
    elif point in RETURNS:
        driver, marker = fx.spawn_driver("part", root, env_for(root), point), root / f"{point}.held"
    else:
        driver, marker = fx.spawn_driver("start", root, env_for(root, WF_HOLD=point)), root / f"{point}.held"
    wait_for(lambda: marker.exists() or driver.poll() is not None, 120)
    assert driver.poll() is None, f"{point}: the driver ended by itself with {driver.returncode}, before it was killed"
    if point in fx.CHILD_NODES:  # the other part goes on meanwhile: killed in the middle of a step, it would rightly do that step again
        wait_for(lambda: one_part_done(root), 120)
    fx.hard_kill(root, driver)
    return root, finish_in_new_process(root)


@pytest.fixture(scope="module")
def killed(tmp_path_factory) -> dict[str, tuple[Path, dict]]:
    """Every scenario runs in its own folder and its own processes, a few of them at a time: each takes the memory of the whole daemon."""
    roots = {point: tmp_path_factory.mktemp(point.replace("_", "")) for point in (*POINTS, "rollback", *RETURNS)}
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(roots, pool.map(held_killed_and_recovered, roots, roots.values())))


@pytest.mark.parametrize("point", POINTS)
def test_kill_at_every_node_then_recover_runs_each_node_once(killed, baseline, point):
    root, digest = killed[point]
    assert digest == baseline
    counts = fx.node_counts(root / "counter.log")
    held = "submit" if point == "submit_accept" else point
    for node, normal in NORMAL.items():
        if node == held:
            assert normal <= counts[node] <= 2 * normal, node
        else:
            assert counts[node] == normal, node
    assert len((root / "provider.log").read_text().splitlines()) == 1
    unsure = fx.node_counts(root / "counter.log", "unsure")
    assert unsure == ({"submit": 1} if point == "submit_accept" else {})


@pytest.mark.parametrize("point", RETURNS)
def test_kill_while_one_part_is_sent_back_loses_neither_the_way_nor_the_other_part(killed, baseline, point):
    root, digest = killed[point]
    assert digest["passed"] and [part[:2] for part in json.loads(digest["summary"])["parts"]] == [["a", "completed"], ["b", "completed"]]
    counts = fx.counts(root / "counter.log")
    runs = {run_id for run_id, _ in counts}
    assert len(runs) == 3, "no part was made anew"
    main = min(runs, key=len)
    assert [counts[(f"{main}:part:b", node)] for node in fx.CHILD_NODES] == [1, 1, 1]
    # Before the part itself had gone back it still has its old result, and that is what the run goes on with.
    again = 1 if point == "claimed" else 2
    assert [counts[(f"{main}:part:a", node)] for node in fx.CHILD_NODES] == [1, again, again]
    assert counts[(main, "plan")] == 1 and counts[(main, "spawn")] == counts[(main, "deliver")] == 2


def test_kill_right_after_rollback_recovers_into_the_fork_not_the_old_end(killed, baseline):
    root, digest = killed["rollback"]
    assert digest == baseline
    counts = fx.node_counts(root / "counter.log")
    assert counts["plan"] == 1 and counts["spawn"] == 1
    assert counts["assemble"] == 3 and counts["collect"] == 2 and counts["deliver"] == 2
    assert len((root / "provider.log").read_text().splitlines()) == 2, "the step that is done again asks again"
