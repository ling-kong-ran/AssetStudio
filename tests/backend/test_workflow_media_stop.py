"""What the workshops of motions, sounds, interfaces, scenes and effects do below their steps ends with the run, and what broke
down there says nothing about the work."""

from __future__ import annotations

import functools
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest
from sound_designs import PLATE

from core_daemon import headless, media, motion_edit, motion_library, motion_mocap, motion_t2m, run_program, scene_compose, scene_director, scenes, vfx_textures
from core_daemon.motion_design import clips as motions, look
from core_daemon.presets import paid_export
from core_daemon.scene_design import camera, schema, sets, skins, terrain
from core_daemon.sound_design import clips, files, library, make
from core_daemon.store import Problem, Store
from core_daemon.vfx import gas, stage
from core_daemon.workflow import procs
from core_daemon.workflow.records import Records
from core_daemon.workflow.types import Cancelled

SOON = 20  # seconds on a busy computer; what is stopped here would go on for a minute or for ever
SCRIPTS = pytest.mark.skipif(os.name == "nt", reason="stands in for a program with a script that says what runs it")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def run(store):
    """The stop of a run in whose step this test stands, and the programs it has recorded."""
    stop, records = threading.Event(), Records(store)
    with procs.bind(records, "run", lambda: "step", stop=stop):
        yield stop, records


def set_once(stop, condition):
    """Sets the stop as soon as `condition` holds. Returns when that was."""
    at = []

    def watch():
        end = time.monotonic() + 40
        while not condition() and time.monotonic() < end:
            time.sleep(0.02)
        at.append(time.monotonic())
        stop.set()

    threading.Thread(target=watch, daemon=True).start()
    return at


# ---------------------------------------------------------------------------------------------------------- programs
def program(path: Path, source: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def recording(folder: Path) -> Path:
    path = folder / "clip.mp4"
    path.write_bytes(b"no format that anything else reads")
    return path


STARTS = {
    "motion from words": ("ASSET_STUDIO_LOCAL_T2M_CMD", lambda store, folder: motion_t2m.generate_text_motion(
        motion_t2m.T2MRequest(prompt="a walk"), provider="local_neural", store=store)),
    "motion from a video": ("ASSET_STUDIO_GVHMR_CMD", lambda store, folder: motion_mocap.resolve_backend("gvhmr").extract(
        recording(folder), max_seconds=5, max_fps=30, max_frames=100, max_dim=640, foot_lock=True)),
    "sound of a video": ("ASSET_STUDIO_FFMPEG", lambda store, folder: clips.keep(store, recording(folder))),
}


@SCRIPTS
@pytest.mark.parametrize("what", STARTS)
def test_a_program_of_a_workshop_ends_with_the_run(run, store, tmp_path, monkeypatch, what):
    stop, records = run
    name, start = STARTS[what]
    up = tmp_path / "up"
    monkeypatch.setenv(name, str(program(tmp_path / "program", f"import pathlib, time\npathlib.Path({str(up)!r}).touch()\ntime.sleep(60)")))
    stopped = set_once(stop, lambda: up.exists() and records.procs())  # recorded, so that a restart would end it too
    with pytest.raises(Cancelled):
        start(store, tmp_path)
    assert time.monotonic() - stopped[0] < SOON and not records.procs()


@SCRIPTS
@pytest.mark.parametrize("ends, status", [("import sys; sys.exit('no sound in it')", 422), ("import os; os.kill(os.getpid(), 11)", 502), ("import time; time.sleep(60)", 502)],
                         ids=["refuses the file", "crashes", "hangs"])
def test_only_a_refusal_of_ffmpeg_says_something_about_the_file(store, tmp_path, monkeypatch, ends, status):
    monkeypatch.setenv("ASSET_STUDIO_FFMPEG", str(program(tmp_path / "program", ends)))
    monkeypatch.setattr(files, "FFMPEG_SECONDS", 1)
    with pytest.raises(Problem) as told:
        clips.keep(store, recording(tmp_path))
    assert told.value.status == status, told.value


@pytest.mark.parametrize("code, windows, crash", [
    (0, True, False), (1, True, False), (4294967274, True, False), (3199971767, True, False),  # -22 and "invalid data" of ffmpeg
    (0xC0000005, True, True), (0xC0000409, True, True), (0xC000013A, True, True), (0xD0000000, True, False),
    (0, False, False), (1, False, False), (234, False, False), (183, False, False), (-11, False, True), (139, False, True), (-9, False, True)])
def test_what_a_program_says_with_its_exit_code_is_no_crash(code, windows, crash):
    assert run_program.crashed(code, windows=windows) == crash


@pytest.mark.parametrize("code, status", [(4294967274, 422), (3199971767, 422), (0xC0000005, 502)])
def test_ffmpeg_on_windows_can_say_that_a_video_has_no_sound(store, tmp_path, monkeypatch, code, status):
    monkeypatch.setattr(run_program, "crashed", functools.partial(run_program.crashed, windows=True))
    monkeypatch.setattr(run_program, "run", lambda *args, **options: (code, b"", b"Output file does not contain any stream", False))
    monkeypatch.setenv("ASSET_STUDIO_FFMPEG", sys.executable)
    with pytest.raises(Problem) as told:
        clips.keep(store, recording(tmp_path))
    assert told.value.status == status, told.value


# --------------------------------------------------------------------------------------------- many pieces in a row
def stops_after_one(monkeypatch, stop, module, name, answer=None):
    """`module.name` is stopped in its first call. Returns the calls."""
    calls, real = [], answer or getattr(module, name)

    def once(*args, **options):
        calls.append(1)
        stop.set()
        return real(*args, **options)

    monkeypatch.setattr(module, name, once)
    return calls


def test_a_stop_between_two_takes_of_a_sound_leaves_none_in_the_library(run, store, monkeypatch):
    calls = stops_after_one(monkeypatch, run[0], make, "take")
    with pytest.raises(Cancelled):
        make.save(store, PLATE, {}, name="Tray", category="sfx", takes=[0, 1, 2])
    assert len(calls) == 1 and library.count(store) == 0


def test_a_stop_ends_the_film_of_a_motion(run, monkeypatch):
    calls = stops_after_one(monkeypatch, run[0], look, "picture")
    motion = motions.opened(None, {"presetId": "walk_cycle"})["motion"]
    with pytest.raises(Cancelled):
        look.film(motion)
    assert len(calls) == 1


def test_a_stop_between_two_clips_of_a_character_leaves_nothing(run, store, monkeypatch):
    from scene_fixtures import FIGURE

    figure = store.import_path(FIGURE, skeleton_standard="assetstudio_mannequin")["id"]
    calls = stops_after_one(monkeypatch, run[0], motion_edit, "retarget_motion")
    with pytest.raises(Cancelled):
        motion_library.pack_clips_into_glb(store, figure, [{"name": "Walk", "presetId": "walk_cycle"}, {"name": "Punch", "presetId": "punch_jab"}])
    assert len(calls) == 1 and [row["id"] for row in store.list_assets()] == [figure]


def test_a_stop_between_two_pictures_of_a_scene_keeps_the_first(run, store, monkeypatch):
    from test_scene_compose import _drawn_design

    kept, plan = [], _drawn_design("one", "two")
    monkeypatch.setattr(media, "image_route", lambda store, **_: "image_channel")
    calls = stops_after_one(monkeypatch, run[0], vfx_textures, "generate_vfx_texture", lambda *args, **options: {"textureId": "0" * 16})
    with pytest.raises(Cancelled):
        scene_compose.compose_scene(store, {"items": [{"id": "a", "assetId": "own", "vfx": plan["graph"], "name": "x", "category": plan["category"], "color": plan["color"]}]},
                                    name="Glade", keep=lambda items: kept.append(str(items)))
    assert len(calls) == 1 and len(kept) == 1 and "0" * 16 in kept[0]


def test_a_stop_ends_the_building_of_a_set(run, store, monkeypatch):
    calls = stops_after_one(monkeypatch, run[0], skins, "of")
    monkeypatch.setattr(terrain, "put", lambda *args: pytest.fail("went on"))
    sets._floor.cache_clear()
    with pytest.raises(Cancelled):
        sets.build(store, schema.blank()["set"])
    assert calls and not list(sets.folder(store).iterdir())


def test_a_stop_before_a_package_counts_ends_the_export(run, store, tmp_path, monkeypatch):
    from scene_fixtures import FIGURE

    made = scene_compose.compose_scene(store, {"assetIds": [store.import_path(FIGURE)["id"]]}, name="Glade")
    scene = scenes.get_scene(store, made["sceneId"])["scene"]
    stops_after_one(monkeypatch, run[0], camera, "bake")
    monkeypatch.setattr(paid_export, "authorize_export", lambda *args, **options: pytest.fail("counted"))
    with pytest.raises(Cancelled):
        scene_director.export_scene_bundle(store, {"scene": scene, "target": "godot"})


# ------------------------------------------------------------------------------------------------------ the page
BUSY = "()=>{for(;;);}"  # nothing reaches a page that computes, not even its own timers
SILENT = "()=>new Promise(()=>{})"


@pytest.fixture
def browser(page_browser):
    made = headless.Browser("test")
    yield made
    made.call(made.close)


def page_of(browser):
    return browser.page(lambda route: route.fulfill(content_type="text/html", body=""), Path(os.devnull))


@pytest.mark.parametrize("never", [BUSY, SILENT])
def test_a_stop_ends_what_a_page_is_doing(run, browser, never):
    stop, _ = run
    began = set_once(stop, lambda: browser.process is not None)
    with pytest.raises(Cancelled):
        browser.call(lambda: page_of(browser).evaluate(never))
    assert time.monotonic() - began[0] < SOON and browser.browser is None
    stop.clear()
    assert browser.call(lambda: page_of(browser).evaluate("6*7")) == 42, "the next piece of work gets a browser of its own"


def test_a_browser_whose_end_is_not_noticed_does_not_hold_up_the_stop(run, browser, monkeypatch):
    """Playwright waits for ever when the browser goes while it opens a page. Here the end is left out, to the same effect."""
    stop, _ = run
    browser.call(lambda: page_of(browser))
    alive = browser.process
    with monkeypatch.context() as patched:
        patched.setattr(procs, "kill_tree", lambda *process: True)
        patched.setattr(headless, "NOTICES", 0.5)
        began = set_once(stop, lambda: True)
        with pytest.raises(Cancelled):
            browser.call(lambda: page_of(browser).evaluate(SILENT))
        assert time.monotonic() - began[0] < SOON
    stop.clear()
    assert browser.call(lambda: page_of(browser).evaluate("6*7")) == 42 and browser.process != alive
    assert procs.kill_tree(*alive)


def test_a_time_limit_ends_what_a_page_is_doing(browser):
    browser.call(lambda: page_of(browser))
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        browser.call(lambda: page_of(browser).evaluate(BUSY), 0.5)
    assert time.monotonic() - began < SOON


def test_what_a_page_refused_before_the_stop_is_not_called_a_stop(run, browser):
    from playwright.sync_api import Error

    with pytest.raises(Error, match="broken"):
        browser.call(lambda: page_of(browser).evaluate("()=>{throw new Error('broken')}"))


# ------------------------------------------------------------------------------------------------------ gases
@pytest.fixture
def solver(page_browser, monkeypatch, tmp_path):
    """The page with a simulation that never ends."""
    built = tmp_path / "page.js"
    built.write_text("var StudioReview={simulate:()=>new Promise(()=>{}),noCard:async()=>''}", encoding="utf-8")
    monkeypatch.setattr(stage, "script", lambda: built)
    monkeypatch.setattr(stage, "COMPUTE", {"headless": True})
    monkeypatch.setattr(gas, "_card", [])
    monkeypatch.setattr(gas, "_folder", [tmp_path / "gas"])
    monkeypatch.setitem(gas._known, "simulated_test", dict(grid=[4, 4, 4], physics=dict(frames=2, overlap=0, loop=False)))
    return "simulated_test"


def at_work():
    """Whether a browser of the test simulates now."""
    return any(thread.name == "vfx-gas" for thread in threading.enumerate())


def test_a_simulation_ends_with_the_run_and_the_next_one_starts(run, solver, monkeypatch):
    stop, _ = run
    stopped = set_once(stop, at_work)
    with pytest.raises(Cancelled):
        gas.png(solver)
    assert time.monotonic() - stopped[0] < SOON and not gas._running.locked() and gas.missing([solver]) == [solver]


def test_a_simulation_has_a_time_limit_that_holds(solver, monkeypatch):
    monkeypatch.setattr(gas, "PATIENCE", 3)
    began = time.monotonic()
    with pytest.raises(Problem) as told:
        gas.png(solver)
    assert told.value.code == "VFX_GAS" and "3" in str(told.value) and time.monotonic() - began < SOON


def test_waiting_for_the_simulation_of_somebody_else_ends_with_the_run(run, solver):
    stop, _ = run
    with gas._running, gas._asking:
        threading.Timer(0.2, stop.set).start()
        for wait in (lambda: gas.png(solver), gas.obstacle):
            with pytest.raises(Cancelled):
                wait()
