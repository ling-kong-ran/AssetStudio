"""What a person changes in Settings > Limits counts from the next use on: one place for each limit that has no test of its own."""
from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest
from limits_fixture import changed
from motion_designs import from_clip
from sound_designs import one
from vfx_designs import synthetic

from core_daemon import const, formats, live_turns, single_asset_jobs, skill_store
from core_daemon.motion_design import schema as motions
from core_daemon.production import ProductionJobManager
from core_daemon.solid_model import construct
from core_daemon.sound_design import schema as sounds
from core_daemon.store import Store
from core_daemon.vfx import particles
from core_daemon.vfx import schema as effects
from core_daemon.workflow.kinds import draw


def _sound(seconds: float) -> list:
    return sounds.problems(one({"type": "noise", "slope": -3}, seconds=seconds))


def _motion(seconds: float) -> list:
    return motions.problems(from_clip("walk", seconds), {"walk": {"seconds": 900, "loop": False}})


def _effect(seconds: float) -> list:
    graph = synthetic("shield")["graph"]
    graph["design"]["phases"][0]["frames"] = round(seconds * effects.FPS)
    return [one for one in effects.problems(graph) if "phases" in str(one)]


@pytest.mark.parametrize("name, problems, contract", [
    ("size.sound", _sound, sounds.contract), ("size.motion", _motion, motions.contract), ("size.effect", _effect, effects.contract)])
def test_a_work_may_be_as_long_as_the_settings_say_and_the_model_hears_it(tmp_path, name, problems, contract):
    usual = const.const(name)
    assert not problems(usual - 1) and problems(usual + 1)
    before = contract()
    with changed(tmp_path, **{name.replace(".", "__"): usual / 60 + 1}):
        assert not problems(usual + 1) and problems(usual + 61)
        assert contract() != before
    with changed(tmp_path, **{name.replace(".", "__"): 0.1}):
        assert problems(7) and not problems(5)
    assert contract() == before


def test_how_much_particle_data_an_effect_holds_follows_the_settings(tmp_path):
    rows = 1000, 4096, 12  # 188 MB
    particles.fits("layers.sparks.count", rows)
    with pytest.raises(formats.SpecError, match="256 MB"):
        particles.fits("layers.sparks.count", rows, held=100 << 20)
    with changed(tmp_path, size__effect_data=300):
        particles.fits("layers.sparks.count", rows, held=100 << 20)
    with changed(tmp_path, size__effect_data=100), pytest.raises(formats.SpecError, match="188 MB.*100 MB.*一个特效的粒子数据"):
        particles.fits("layers.sparks.count", rows)
    assert not const.fits("size.effect_data", 513), "no engine opens a larger one"


def test_how_many_faces_a_model_may_have_follows_the_settings(tmp_path):
    boxes = [["box", "body", 0, 0, 0, 10, 10, 10, {"array": [20, 4, 0, 0]}]]
    assert construct(boxes, [1, 1, 1])
    with changed(tmp_path, model3d__faces=100), pytest.raises(ValueError, match="100"):
        construct(boxes, [1, 1, 1])


def test_how_many_lessons_go_with_a_chapter_follows_the_settings(tmp_path):
    store = Store(tmp_path / "library")

    def learn(number: int) -> list:
        skill_store.add_lesson(store, skill="assetstudio-vfx", situation=f"When making ring {number}.", lesson=f"Use the ratio {number}." * 40,
                               author_kind="user")
        return skill_store.list_lessons(store, skill="assetstudio-vfx", chapter="SKILL")

    with changed(tmp_path, told__lessons=3):
        assert [len(learn(n)) for n in range(5)] == [1, 2, 3, 3, 3]
    assert len(learn(5)) == 4


def test_how_many_jobs_run_at_once_follows_the_settings_from_the_next_one_on(tmp_path):
    manager, going, goes_on = ProductionJobManager(Store(tmp_path / "library")), [], threading.Event()

    def work(number: int):
        going.append(number)
        goes_on.wait(20)
        return {"id": str(number)}

    def under_way(count: int) -> bool:
        end = time.monotonic() + 5
        while len(going) < count and time.monotonic() < end:
            time.sleep(0.02)
        time.sleep(0.2)  # one too many would have started by now
        return len(going) == count

    try:
        with changed(tmp_path, together__jobs=1):
            first = [manager.submit("bake", lambda n=n: work(n)) for n in range(2)]
            assert under_way(1)
        later = manager.submit("bake", lambda: work(2))
        assert under_way(2)
        goes_on.set()
        end = time.monotonic() + 10
        while any(manager.get_status(job)["status"] != "succeeded" for job in (*first, later)) and time.monotonic() < end:
            time.sleep(0.02)
        assert sorted(going) == [0, 1, 2] and all(manager.get_status(job)["status"] == "succeeded" for job in (*first, later))
    finally:
        goes_on.set()
        manager._stop_event.set()


def test_how_long_an_outside_agent_may_be_quiet_follows_the_settings(tmp_path):
    store = Store(tmp_path / "library")
    key = "sa_" + "a" * 20
    file = store.exports / "single_assets" / key / "job.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"id": key, "stage": "planning", "name": "Crate", "revisions": [], "turnaround": {"status": "needed"}}), encoding="utf-8")
    os.utime(file, (time.time() - 300,) * 2)
    assert single_asset_jobs.get_job(store, key)["stage"] == "modeling"
    with changed(tmp_path, wait__outside_agent=4):
        assert single_asset_jobs.get_job(store, key)["stage"] == "failed"


def test_how_many_pictures_a_step_draws_at_once_follows_the_settings(tmp_path, monkeypatch):
    lock, now, most = threading.Lock(), [0], [0]

    def drawn(ctx, prompt, **_):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.1)
        with lock:
            now[0] -= 1
        return SimpleNamespace(path=tmp_path / "a.png", warning=None)

    monkeypatch.setattr(draw.ai, "draw", drawn)
    monkeypatch.setattr(draw.gates, "task_id", lambda: "sheet")
    step = SimpleNamespace(ctx=None, file=None, settings={"references": [], "shape": None, "clear": False, "prompt": "a crate", "count": 8})
    with changed(tmp_path, together__pictures=2):
        assert len(draw._run(step)["pictures"]) == 8 and most == [2]
    draw._run(step)
    assert most == [4]


def test_how_many_finished_agent_sessions_are_kept_follows_the_settings(tmp_path):
    store = Store(tmp_path / "library")

    def session(status: str) -> str:
        made = live_turns.create("make a crate", store=store, scope="model_3d")[0]["id"]
        live_turns.finish(made, status=status)
        return made

    broken = session("failed")
    finished = [session("completed") for _ in range(4)]
    with changed(tmp_path, disk__sessions=2):
        finished.append(session("completed"))
    kept = {turn["id"] for turn in live_turns.list_turns(store)}
    assert kept == {broken, *finished[-2:]}
