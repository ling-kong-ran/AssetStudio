"""What the workshops of motions, sounds, interfaces, scenes and effects do below their steps ends with the run, and what broke
down there says nothing about the work."""

from __future__ import annotations

import contextlib
import functools
import os
import socket
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from image_channel import artist
from limits_fixture import changed
from scene_fixtures import actor, scene as whole_scene, shot, walker
from sound_designs import PLATE

from core_daemon import headless, motion_edit, motion_library, motion_mocap, motion_t2m, run_program, scene_compose, scenes, vfx_textures
from core_daemon.motion_design import clips as motions, look
from core_daemon.presets import paid_export
from core_daemon.scene_design import air, camera, cells, cover as cover_module, engines, grain, relief, schema, sets, skins, sky, terrain
from core_daemon.scene_design.cover import Cover
from core_daemon.scene_design.glb import Glb
from core_daemon.sound_design import clips, library, make
from core_daemon.store import Passing, Problem, Store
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


def film(folder: Path) -> Path:
    """Its length is read before the program is started."""
    path = folder / "clip.mp4"
    written = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for _ in range(5):
        written.write(np.zeros((64, 64, 3), np.uint8))
    written.release()
    return path


STARTS = {
    "motion from words": ("ASSET_STUDIO_LOCAL_T2M_CMD", lambda store, folder: motion_t2m.generate_text_motion(
        motion_t2m.T2MRequest(prompt="a walk"), provider="local_neural", store=store)),
    "motion from a video": ("ASSET_STUDIO_GVHMR_CMD", lambda store, folder: motion_mocap.resolve_backend("gvhmr").extract(
        film(folder), max_fps=30, max_dim=640, foot_lock=True)),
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
    minutes = 1 / 60 if "sleep" in ends else 10  # the others end by themselves, however slowly a busy computer starts them
    with changed(tmp_path, wait__program=minutes), pytest.raises(Problem) as told:
        clips.keep(store, recording(tmp_path))
    assert told.value.status == status and ("其他本地程序" in str(told.value)) == ("sleep" in ends), told.value


def test_what_a_program_says_with_its_exit_code_is_no_crash(subtests):
    for code, windows, crash in [
        (0, True, False), (1, True, False), (4294967274, True, False), (3199971767, True, False),  # -22 and "invalid data" of ffmpeg
        (0xC0000005, True, True), (0xC0000409, True, True), (0xC000013A, True, True), (0xD0000000, True, False),
        (0, False, False), (1, False, False), (234, False, False), (183, False, False), (-11, False, True), (139, False, True), (-9, False, True)]:
        with subtests.test(code=code, windows=windows):
            assert run_program.crashed(code, windows=windows) == crash


@pytest.mark.parametrize("line, windows, posix", [
    (r"C:\tools\mine.py {prompt_file}", [r"C:\tools\mine.py", "{prompt_file}"], ["C:toolsmine.py", "{prompt_file}"]),
    (r"\\server\share\x.py 'C:\a b\c'", [r"\\server\share\x.py", r"C:\a b\c"], [r"\serversharex.py", r"C:\a b\c"]),
    (r'"C:\a b\\" --x="" -c "say \"hi\"" #1', ["C:\\a b\\", "--x=", "-c", 'say "hi"', "#1"], ["C:\\a b\\", "--x=", "-c", 'say "hi"', "#1"]),
])
def test_a_command_line_somebody_typed_becomes_its_words(line, windows, posix):
    assert (run_program.words(line, windows=True), run_program.words(line, windows=False)) == (windows, posix)


def test_what_an_older_program_of_windows_says_can_be_read():
    said = "拒绝访问。".encode("gbk") + b"\r\n" + "没有生成 out.glb".encode() + b"\n"
    assert run_program.text(said, console="gbk") == "拒绝访问。\r\n没有生成 out.glb\n"
    assert run_program.text("材质\n".encode()[1:] + b"ok", console=None) == "\ufffd\ufffd质\nok"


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
    artist(monkeypatch, None)
    calls = stops_after_one(monkeypatch, run[0], vfx_textures, "draw", lambda *args, **options: {"textureId": "0" * 16})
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


VALLEY = {"flat": 12, "height": 60, "scale": 150, "sharp": .7, "seed": 11}
GRAVEL = {"color": "#6b5a3f", "rough": .8, "metal": 0, "grain": {"scale": .1, "contrast": .5, "bump": .5, "fine": 1, "lumps": .7, "seed": 3}}
SOIL = {"color": "#6b5a3f", "rough": .8, "metal": 0}
SKY = {"type": "air", "sun": {"height": 30, "side": 150}, "haze": .3123, "strength": 1, "clouds": {"cover": .4, "size": 1800, "height": 1200, "depth": 800, "seed": 1}}


def filmed(store):
    """A walk through a set, seen by a camera that goes along."""
    who = store.import_bytes(walker(), "walker")["id"]
    camera.bake(store, whole_scene([actor("one", who)], [shot(subjects=["one"], follow="always")], frames=96))


def ground(store):
    skin = skins.of(store, SOIL)
    cover = Cover(skin, relief.Relief(VALLEY, 500), terrain.cell_edge(skin, 500, True))
    terrain.put(Glb(), "ground", cover, 500, terrain.FADES * 500, None)


# What is long: the function that is called again and again in it, and how often it may still begin after the stop, which is once for
# every thread that works on it and for every call between two looks at the stop. What is remembered is worked out once in a process,
# so no two of them share a haze.
LONG = {
    "hills": (relief, "_hill", 4, lambda store: relief.Relief(VALLEY, 500)),
    "furrows": (relief, "_furrows", 4, lambda store: relief.Relief(VALLEY, 500)),
    "what the ground sees of the sky": (cv2, "remap", 4, lambda store: relief.Relief(VALLEY, 500)),
    "cells of the ground": (terrain, "_block", 0, ground),
    "far ground": (cover_module, "_height", 4, lambda store: Cover(skins.of(store, GRAVEL, (0,)), relief.Relief(None, 900), 1.0).picture()),
    "bodies of a material": (cells, "noise", 4, lambda store: grain.surface(GRAVEL)),
    "pictures of a material": (skins, "_jpeg", 4, lambda store: [level.result() for level in skins._grown(GRAVEL, (0, 1, 2)).levels]),
    "light of the air": (air, "_towards_sun", 1, lambda store: air._often(air.Air(.3124), (.2,) * len(air.WAVES))),
    "sky": (air, "_from_all_sides", 4, lambda store: air._seen(.3125, 30, (.2, .2, .2))),
    "shade of the clouds": (cv2, "warpAffine", 0, lambda store: sky.make(SKY, np.full(3, .2), store)),
    "frames of a camera": (camera.Solver, "at", 0, filmed),
    "poses for a camera": (camera, "_outline", 0, filmed),
}


@pytest.mark.parametrize("what", LONG)
def test_long_work_on_a_set_and_its_camera_looks_at_the_stop_between_two_pieces(run, store, monkeypatch, what):
    place, name, more, work = LONG[what]
    calls = stops_after_one(monkeypatch, run[0], place, name)
    with pytest.raises(Cancelled):
        work(store)
    time.sleep(0.3)  # what other threads would still begin
    assert calls and len(calls) - 1 <= more


def test_a_stop_before_a_package_counts_ends_the_export(run, store, tmp_path, monkeypatch):
    from scene_fixtures import FIGURE

    made = scene_compose.compose_scene(store, {"assetIds": [store.import_path(FIGURE)["id"]]}, name="Glade")
    scene = scenes.get_scene(store, made["sceneId"])["scene"]
    stops_after_one(monkeypatch, run[0], camera, "bake")
    monkeypatch.setattr(paid_export, "authorize_export", lambda *args, **options: pytest.fail("counted"))
    with pytest.raises(Cancelled):
        engines.export(store, scene, "godot", "project", title="Glade", ident=made["sceneId"])


# ------------------------------------------------------------------------------------------------------ the page
BUSY = "()=>{for(;;);}"  # nothing reaches a page that computes, not even its own timers
SILENT = "()=>new Promise(()=>{})"


@pytest.fixture
def hurried(monkeypatch):
    """Edge takes up to ten seconds to end when it is asked. Here it is ended by force after half a second."""
    monkeypatch.setattr(headless, "CLOSES", 0.5)


@pytest.fixture
def browser(page_browser, hurried):
    made = headless.Browser("test")
    yield made
    made.call(made.close)


def page_of(browser):
    return browser.page(lambda route: route.fulfill(content_type="text/html", body=""), Path(os.devnull))


def drawing(browser):
    """The programs behind a browser that is up."""
    worker = browser.worker
    return [worker.process, worker.node] if worker and worker.page is not None else None


def gone(*programs):
    end = time.monotonic() + SOON
    while any(procs.same_process(*program) for program in programs) and time.monotonic() < end:
        time.sleep(0.05)
    return not any(procs.same_process(*program) for program in programs)


@pytest.mark.parametrize("never", [BUSY, SILENT])
def test_a_stop_ends_what_a_page_is_doing(run, browser, never):
    stop, _ = run
    began = set_once(stop, lambda: drawing(browser))
    with pytest.raises(Cancelled):
        browser.call(lambda: page_of(browser).evaluate(never))
    assert time.monotonic() - began[0] < SOON and browser.worker is None
    stop.clear()
    assert browser.call(lambda: page_of(browser).evaluate("6*7")) == 42, "the next piece of work gets a browser of its own"


@pytest.fixture
def opens_for_ever(monkeypatch):
    """The browser of the first page dies while it is opened, and Playwright does what it sometimes does then: it waits for an answer
    that never comes, until its driver ends. Tells the programs that were up."""
    real, seen = headless._Worker.open, []

    def opening(worker, answer, script):
        page = real(worker, answer, script)
        if not seen:
            seen.extend([worker.process, worker.node])
            procs.kill_tree(*worker.process)
            with socket.create_server(("127.0.0.1", 0)) as nobody:
                worker.driver.request.new_context(timeout=0).get(f"http://127.0.0.1:{nobody.getsockname()[1]}/")
        return page

    monkeypatch.setattr(headless._Worker, "open", opening)
    return seen


def test_a_browser_that_dies_while_it_opens_a_page_frees_the_turn_by_itself(browser, opens_for_ever):
    """No run stands behind a request of the app or of an agent, so that nobody could stop it."""
    began = time.monotonic()
    with pytest.raises(ConnectionError):
        browser.call(lambda: page_of(browser))
    assert time.monotonic() - began < headless.OPENS and gone(*opens_for_ever), "nothing it started stays behind"
    assert browser.call(lambda: page_of(browser).evaluate("6*7")) == 42


def test_a_page_that_computes_without_a_pause_has_a_limit_for_each_answer(browser, monkeypatch, tmp_path):
    monkeypatch.setattr(headless, "HEARD", 1)
    page = browser.call(lambda: page_of(browser))  # with all the time a busy computer needs for it
    began = time.monotonic()
    with changed(tmp_path, wait__page=1 / 60), pytest.raises(TimeoutError, match="后台画一组画面"):
        browser.call(lambda: headless.ask(page, BUSY, None), page=page)
    assert time.monotonic() - began < SOON + headless.OPENS


def test_the_page_says_itself_that_it_had_too_little_time(browser, tmp_path):
    from playwright.sync_api import Error

    page = browser.call(lambda: page_of(browser))  # with all the time a busy computer needs for it
    with changed(tmp_path, wait__page=0.5 / 60), pytest.raises(Error, match="No answer in time"):
        browser.call(lambda: headless.ask(page, SILENT, None), page=page)


def test_many_answers_may_take_longer_together_than_one(browser, monkeypatch, tmp_path):
    monkeypatch.setattr(headless, "HEARD", 0.1)
    page = browser.call(lambda: page_of(browser))

    def film():
        return [headless.ask(page, "k=>new Promise(done=>setTimeout(()=>done(k),500))", k) for k in range(5)]

    with changed(tmp_path, wait__page=1.4 / 60):
        assert browser.call(film, page=page) == list(range(5))


def test_a_thread_that_was_given_up_leaves_the_next_browser_alone(run, browser, monkeypatch):
    stop, _ = run
    monkeypatch.setattr(headless, "NOTICES", 0.2)
    browser.call(lambda: page_of(browser))
    first, held, goes_on = browser.worker, threading.Event(), threading.Event()

    def still_busy():
        held.set()
        goes_on.wait(SOON)  # nothing ends this: not the end of its browser, not that of its driver

    began = set_once(stop, held.is_set)
    with pytest.raises(Cancelled):
        browser.call(still_busy)
    assert time.monotonic() - began[0] < SOON and browser.worker is None
    stop.clear()
    page = browser.call(lambda: page_of(browser))
    second, programs = browser.worker, drawing(browser)
    goes_on.set()
    first.join(SOON)
    assert not first.is_alive() and browser.worker is second is not first
    assert browser.call(lambda: page.evaluate("6*7"), page=page) == 42 and all(procs.same_process(*program) for program in programs)


def test_a_browser_that_died_while_nobody_drew_is_replaced(browser):
    browser.call(lambda: page_of(browser))
    dead = browser.worker.process
    for _ in range(3):  # whether Playwright has noticed it by now is a matter of luck
        before = browser.worker.process
        procs.kill_tree(*before)
        assert gone(before)
        assert browser.call(lambda: page_of(browser).evaluate("6*7")) == 42
    assert browser.worker.process != dead


def test_a_browser_that_crashes_at_work_is_named_as_the_reason(browser):
    page, up = browser.call(lambda: page_of(browser)), threading.Event()
    threading.Thread(target=lambda: up.wait(SOON) and procs.kill_tree(*browser.worker.process), daemon=True).start()
    with pytest.raises(ConnectionError):
        browser.call(lambda: up.set() or page.evaluate(SILENT), page=page)
    assert browser.call(lambda: page_of(browser).evaluate("6*7")) == 42


def test_a_page_that_crashes_is_a_crash_and_its_own_error_is_none(run, browser):
    from playwright.sync_api import Error

    def crash():
        page = page_of(browser)
        with contextlib.suppress(Error):
            page.goto("chrome://crash")
        page.evaluate("6*7")

    with pytest.raises(headless.Crashed):
        browser.call(crash)
    with pytest.raises(Error, match="its own words"):
        browser.call(lambda: page_of(browser).evaluate("() => { throw new Error('its own words') }"))


def test_a_page_of_a_browser_that_is_gone_says_so(browser):
    page = browser.call(lambda: page_of(browser))
    browser.call(browser.close)
    with pytest.raises(ConnectionError):
        browser.call(lambda: page.evaluate("6*7"), page=page)


def test_a_time_limit_ends_what_a_page_is_doing(browser, tmp_path):
    browser.call(lambda: page_of(browser))
    began = time.monotonic()
    with changed(tmp_path, wait__page=0.5 / 60), pytest.raises(TimeoutError, match="后台画一组画面"):
        browser.call(lambda: page_of(browser).evaluate(BUSY), "wait.page")
    assert time.monotonic() - began < SOON


# ------------------------------------------------------------------------------------------------------ gases
@pytest.fixture
def solver(page_browser, hurried, monkeypatch, tmp_path):
    """The page with a simulation that never ends."""
    built = tmp_path / "page.js"
    built.write_text("var StudioReview={simulate:()=>new Promise(()=>{}),noCard:async()=>''}", encoding="utf-8")
    monkeypatch.setattr(stage, "script", lambda: built)
    monkeypatch.setattr(stage, "COMPUTE", {"headless": True})
    monkeypatch.setattr(gas, "_card", [])
    monkeypatch.setattr(gas, "_library", [SimpleNamespace(root=tmp_path)])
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


def test_a_simulation_has_a_time_limit_that_holds(solver, tmp_path):
    began = time.monotonic()
    with changed(tmp_path, wait__program=3 / 60), pytest.raises(Problem) as told:
        gas.png(solver)
    assert told.value.code == "VFX_GAS" and "其他本地程序" in str(told.value) and time.monotonic() - began < SOON
    assert not isinstance(told.value, Passing), "it would take as long again"


def test_a_browser_that_crashes_while_it_simulates_may_not_do_so_again(solver, monkeypatch):
    """What a step does with this: test_workflow_gates."""
    real = headless.Browser.call

    def call(browser, *given, **more):
        def crash():
            end = time.monotonic() + SOON
            while not (browser.worker and browser.worker.page) and time.monotonic() < end:
                time.sleep(0.05)
            procs.kill_tree(*browser.worker.process)

        threading.Thread(target=crash, daemon=True).start()
        return real(browser, *given, **more)

    monkeypatch.setattr(headless.Browser, "call", call)
    with pytest.raises(Passing) as told:
        gas.png(solver)
    assert told.value.code == "VFX_GAS" and "退出" in str(told.value)


def test_waiting_for_the_simulation_of_somebody_else_ends_with_the_run(run, solver):
    stop, _ = run
    with gas._running, gas._asking:
        threading.Timer(0.2, stop.set).start()
        for wait in (lambda: gas.png(solver), lambda: gas.obstacle([solver])):
            with pytest.raises(Cancelled):
                wait()
