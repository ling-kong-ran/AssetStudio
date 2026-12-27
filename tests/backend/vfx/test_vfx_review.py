"""What the review measures and which pictures it makes, with a stage that draws plain squares instead of a browser."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import against, gas, measure, review, stage
from core_daemon.vfx.compile import compile_design
from places import TESTS
from recordings import recorded
from test_vfx_film import video, written
from test_vfx_gas import FLAME, design, own_folder  # noqa: F401  (gas is kept in a folder of the test)

FIXTURES = TESTS / "fixtures/vfx"


def png(level, width, height, square=0.0, middle=False):
    pixels = np.full((height, width, 3), level, np.uint8)
    down, right = (round(side * (1 - square) / 2) if middle else 0 for side in (height, width))
    pixels[down : down + round(height * square), right : right + round(width * square)] = 200
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, "PNG")
    return data.getvalue()


@pytest.fixture
def scene(monkeypatch):
    """`shows(frame, only, without, daylight)` says how much of the picture the effect covers."""
    calls = []

    class Scene:
        shows = staticmethod(lambda frame, only, without, daylight: 0.5)
        middle = False
        reads = staticmethod(lambda frame, only: 1)

    def shot(frame, width, height, *, eye=None, target=None, figures=(), daylight=0.0, only=None, without=None, counting=False):
        if counting:
            return png(Scene.reads(frame, only), width, height)
        calls.append(frame)
        Scene.cameras[(width, height)] = (eye, target)
        Scene.figures[(width, height)] = figures
        Scene.views.append((frame, eye, target, (width, height)))
        return png(10, width, height, 0 if frame < 0 else Scene.shows(frame, only, without, daylight), Scene.middle)

    @contextlib.contextmanager
    def opened(**options):
        yield shot

    monkeypatch.setattr(stage, "stage", opened)
    Scene.calls, Scene.cameras, Scene.figures, Scene.views = calls, {}, {}, []
    return Scene


def look(tmp_path, name="shield", **options):
    graph = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["graph"]
    compiled = compile_design(copy.deepcopy(graph))
    return compiled, graph, review.capture(compiled, tmp_path, layers=graph["layers"], **options)


def reference(tmp_path, picture, *seconds, film=None):
    """A reference video: `film` its pictures, a second of `picture` without any, and `picture` as what was taken at `seconds`."""
    path = tmp_path / "reference.png"
    picture.save(path)
    pictures = film or [cv2.cvtColor(np.asarray(picture.convert("RGB")), cv2.COLOR_RGB2BGR)] * 30
    return against.Film(str(written(tmp_path / "reference.mp4", pictures)), [(at, str(path)) for at in seconds])


FILMED = {"part": [0, 0, 1, 1], "down": 30, "width": 8, "aim": 1}


def test_every_moment_of_a_reference_stands_above_the_same_moment_of_the_effect(tmp_path, scene):
    one = reference(tmp_path, Image.new("RGB", (100, 50), (0, 0, 250)), 0.0, 0.5, 500.0)
    compiled, _, seen = look(tmp_path, films=[one])
    assert compiled.header["total"] > 15 and 15 in scene.calls
    assert [row["seconds"] for row in seen["pairs"]] == [0.0, 0.5, 500.0]
    during, after = (Image.open(io.BytesIO(against.pair(against.Moment(at, Image.open(one.moments[0][1]), Image.open(io.BytesIO(png(10, 640, 360, square))))))) for at, square in ((0.5, 0.5), (500, 0)))
    during, after = np.asarray(during), np.asarray(after)
    assert during.shape == (320 + 4 + 360, 640, 3)
    assert tuple(during[10, 10]) == (0, 0, 250) and tuple(during[334, 10]) == (200, 200, 200) and tuple(after[334, 10]) == (10, 10, 10)
    assert seen["pairs"][1]["current"]["mean"] > 0.1 > 0.05 > seen["pairs"][2]["current"]["mean"], "an effect that is over leaves the empty stage"
    assert Path(seen["comparePath"]).is_file()
    # The effect alone is there too, as large as it was filmed, for whoever compares two versions of it.
    assert [(row["film"], row["seconds"]) for row in seen["filmed"]] == [(0, 0.0), (0, 0.5), (0, 500.0)]
    alone = [Image.open(row["path"]) for row in seen["filmed"]]
    assert all(one.size == review.WIDE for one in alone) and np.asarray(alone[1]).max() > 100 > 20 > np.asarray(alone[2]).max()
    # Nobody knows yet how the video was filmed, so places in the two pictures say nothing.
    assert seen["differences"] == [] and seen["differencePath"] is None and seen["layersPath"] is None


def test_the_effect_is_filmed_as_the_reference_was(tmp_path, scene):
    look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (200, 100)), 0.0)], view=FILMED)
    eye, target = scene.cameras[(640, 320)]
    away = np.linalg.norm(np.subtract(eye, target))
    # The picture covers eight metres at the target, twice as wide as high, and looks thirty degrees down.
    assert 2 * away * np.tan(np.radians(stage.FOV / 2)) == pytest.approx(4)
    assert target == (0.0, 1, 0.0) and (eye[1] - 1) / away == pytest.approx(0.5)
    look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (100, 200)), 0.0)], view={**FILMED, "down": 0, "width": 2})
    assert (320, 640) in scene.cameras


def test_only_the_wanted_part_of_a_reference_is_compared_and_counted(tmp_path, scene):
    """Two pictures side by side under a black bar, of which the right one shows the effect."""
    picture = Image.new("RGB", (400, 120))
    picture.paste((0, 250, 0), (0, 20, 200, 120))
    picture.paste((0, 0, 250), (200, 20, 400, 120))
    view = {"part": [0.5, 1 / 6, 1, 1], "down": 30, "width": 8, "aim": 1}
    _, _, seen = look(tmp_path, films=[reference(tmp_path, picture, 0.0)], view=view)
    (pair,) = seen["pairs"]
    assert against.wanted(picture, view).size == (200, 100) and pair["reference"]["colour"] == "#0000fa", "neither the bar nor the other picture"
    assert pair["current"] == measure.picture(Image.open(io.BytesIO(png(10, 640, 320, 0.5))))
    eye, target = scene.cameras[(640, 320)]
    away = np.linalg.norm(np.subtract(eye, target))
    assert 2 * away * np.tan(np.radians(stage.FOV / 2)) == pytest.approx(4), "the eight metres are those of the part"


def opened(seen, key):
    return json.loads(Path(seen[key]).read_text(encoding="utf-8"))


def test_the_layers_at_the_largest_difference_are_measured_one_by_one(tmp_path, scene):
    """The effect covers half of the picture from the corner; without `foot` a quarter, and nothing changes without `dome`."""
    def shows(frame, only, without, daylight):
        return 0.25 if without == "foot" else 0.5

    scene.shows = staticmethod(shows)
    _, graph, seen = look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (320, 180), (10, 10, 10)), 0.0, 0.5)], view=FILMED)
    first = seen["differences"][0]
    assert first["what"][0] == "brighter" and first["mark"] == 1 and first["across"][0] == -0.5 and first["across"][1] == pytest.approx(0, abs=0.05)
    (row,) = opened(seen, "layersPath")
    assert row["mark"] == 1 and list(row["layers"]) == ["foot"] and "dome" in row["unseen"]
    foot = row["layers"]["foot"]
    assert foot["covers"][0] == pytest.approx(0.25 - 0.0625, abs=0.01) and foot["covers"][1] == pytest.approx(0.1875 / (6 / 12 * 4 / 7), abs=0.01), "the place that differs is six cells wide and four high"
    assert foot["adds"][0] > 0 and "burnsOut" not in foot
    assert Path(seen["differencePath"]).is_file() and Path(seen["alonePath"]).is_file()


def test_a_layer_that_darkens_is_told_with_a_sign_and_one_that_burns_out_with_its_share():
    grey, dark, white = (np.full((10, 10, 3), level, np.int16) for level in (120, 20, 255))
    assert against.does(dark, grey)["adds"] == pytest.approx(-100 / 255, abs=0.001) and against.does(dark, grey)["covers"] == 1
    assert against.does(white, grey)["burnsOut"] == 1 and against.does(white, white) == {"covers": 0, "adds": 0, "burnsOut": 0}


def test_the_stretch_that_was_asked_for_is_filmed_picture_by_picture(tmp_path, scene):
    def draw(i, picture):
        picture[4:12, 2 * (i % 30) : 2 * (i % 30) + 6] = 220

    film = video(90, draw)
    look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (64, 36)), 0.0, film=film)], view=FILMED, closer=[[2.0, 2.3]])
    assert set(range(60, 70)) <= set(scene.calls)


def test_what_shows_single_layers_is_kept_as_the_caller_wants(tmp_path, scene):
    kept = {}
    scene.shows = staticmethod(lambda frame, only, without, daylight: 0.25 if without == "foot" else 0.5)
    _, _, seen = look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (320, 180)), 0.0)], view=FILMED,
                      private=lambda name, data: kept.setdefault(name, data) and f"kept/{name}")
    assert set(kept) == {"alone.png", "layers.json"} and seen["alonePath"] == "kept/alone.png" and seen["layersPath"] == "kept/layers.json"
    assert not (tmp_path / "alone.png").exists() and not (tmp_path / "layers.json").exists()


def test_a_layer_that_changes_nothing_is_named_and_not_shown(tmp_path, scene):
    _, graph, seen = look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (320, 180)), 0.0)], view=FILMED)
    (row,) = opened(seen, "layersPath")
    assert row["layers"] == {} and {"foot", "dome"} <= set(row["unseen"]) and seen["alonePath"] is None


@pytest.mark.parametrize("place, wanted", [(170, 0.5), (90, 0.0), (45, -0.5)])
def test_the_stage_is_lit_as_brightly_as_the_place_of_the_reference(tmp_path, scene, monkeypatch, place, wanted):
    """The empty stage goes from 90 at night to 250 by day, and down to nothing without any light."""
    seen, plain = [], stage.stage

    @contextlib.contextmanager
    def lit(**options):
        with plain(**options) as shot:
            def by(frame, width, height, daylight=0.0, only=None, **rest):
                if only is None and not rest.get("counting"):
                    seen.append(((width, height), daylight))
                return png(round(90 + (160 if daylight > 0 else 90) * daylight), width, height, 0) if frame < 0 else shot(frame, width, height, daylight=daylight, only=only, **rest)

            yield by

    monkeypatch.setattr(stage, "stage", lit)
    look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (320, 180), (place, place, place)), 0.0)], view=FILMED)
    assert {round(light, 1) for size, light in seen if size in ((240, 135), (400, 225))} == {wanted}


def test_an_effect_is_filmed_at_every_picture_of_the_reference_or_the_log_says_at_how_many(tmp_path, scene, monkeypatch):
    said = []
    look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (320, 180)), 0.0)], view=FILMED, log=said.append)
    assert {view[0] for view in scene.views if view[3] == (240, 135)} >= set(range(30)) and not said
    # The people beside the effect are for the eye: what is measured is measured without them.
    assert scene.figures[(240, 135)] == () and scene.figures[(640, 360)] == scene.figures[review.WIDE] != ()
    # With no time for it a few are left, from the first to the last.
    scene.views.clear()
    monkeypatch.setattr(against, "const", lambda name: 0.0)
    _, _, seen = look(tmp_path, films=[reference(tmp_path, Image.new("RGB", (320, 180)), 0.0)], view=FILMED, log=said.append)
    few = {view[0] for view in scene.views if view[3] == (240, 135)}
    assert len(few) < 6 and {0, 29} <= few and any("（共 30 帧）" in line for line in said) and seen["differences"]


def test_which_layers_are_there_at_a_moment():
    compiled = compile_design(json.loads((FIXTURES / "projectile_impact.json").read_text(encoding="utf-8"))["graph"])
    assert "orb" in against.there(compiled.header, 3) and "blast" not in against.there(compiled.header, 3)
    assert "blast" in against.there(compiled.header, 30) and "orb" not in against.there(compiled.header, 30)
    lasting = compile_design(json.loads((FIXTURES / "lasting_aura.json").read_text(encoding="utf-8"))["graph"])
    assert against.there(lasting.header, 0) == against.there(lasting.header, 170) == ["sigil", "wall", "motes", "leaves", "light"]


def test_without_a_reference_video_there_is_nothing_to_compare(tmp_path, scene):
    _, _, seen = look(tmp_path)
    assert seen["pairs"] == seen["filmed"] == [] and seen["comparePath"] is None
    assert [round(row["seconds"] * 30) for row in seen["moments"]] == seen["keyFrames"]
    assert all(Path(row["path"]).is_file() for row in seen["moments"])


def test_a_layer_is_unseen_only_when_neither_night_nor_day_shows_it(tmp_path, scene):
    layers = json.loads((FIXTURES / "area_burst.json").read_text(encoding="utf-8"))["graph"]["layers"]
    drawn = [x["id"] for x in layers if x["kind"] not in ("shake",) and (x.get("look") or {}).get("blend") != "refract"]
    dark, gone = drawn[0], drawn[1]
    scene.shows = staticmethod(lambda frame, only, without, daylight:
                               0.0 if only == gone or (only == dark and not daylight) else 0.5)
    _, _, seen = look(tmp_path, "area_burst")
    assert [i["layerId"] for i in seen["issues"] if i["code"] == "LAYER_UNSEEN"] == [gone]


def test_the_camera_goes_along_with_an_effect_that_travels(tmp_path, scene):
    compiled, _, _ = look(tmp_path, "travelling_shot")
    header = compiled.header
    flight = next(p for p in header["phases"] if any(p["travel"]))
    begin = review.starts(header)
    lasts = flight["frames"] * flight["repeats"]
    covered = np.zeros(review.TINY[::-1])
    covered[: covered.shape[0] // 2, : covered.shape[1] // 2] = 190
    eye, target = stage.framing(review.room(covered, header["extent"]))
    seen = {frame: np.subtract(at, target) for frame, _, at, size in scene.views if frame >= 0 and size == review.WIDE}
    way = np.multiply(flight["travel"], lasts / review.FPS)
    assert seen[0] == pytest.approx(-way), "it begins where the flight begins"
    assert seen[header["total"] - 1] == pytest.approx((0, 0, 0)), "it ends where something is hit"
    middle = [f for f in seen if begin[flight["id"]] < f < begin[flight["id"]] + lasts]
    assert middle and all(0 < np.linalg.norm(seen[f]) < np.linalg.norm(way) for f in middle)
    # The stage without the effect is seen from the same places, or everything would count as a change. Pictures from
    # the side and from above are only looked at.
    ahead = np.subtract(eye, target)

    def places(empty):
        return {tuple(np.round(target, 6)) for frame, eye, target, size in scene.views
                if (frame < 0) == empty and size == review.WIDE and np.allclose(np.subtract(eye, target), ahead)}

    assert places(False) == places(True) and len(places(True)) > 3

    scene.views.clear()
    look(tmp_path, "shield")
    assert len({target for _, _, target, _ in scene.views if target[0] or target[2]}) == 0, "one that stays is filmed from one place"


def spot(across, up, half, level, extent):
    """A bright square `half` metres wide each way around a place above the origin, as seen from `stage.framing(extent)`."""
    eye, target = stage.framing(extent)
    away = np.linalg.norm(np.subtract(eye, target))
    metre = review.TINY[1] / 2 / (away * np.tan(np.radians(stage.FOV / 2)))
    steep = (eye[2] - target[2]) / away
    y, x = np.mgrid[: review.TINY[1], : review.TINY[0]] + 0.5
    x, y = (x - review.TINY[0] / 2) / metre, (review.TINY[1] / 2 - y) / metre / steep + target[1]
    return np.where((abs(x - across) < half) & (abs(y - up) < half), level, 0)


def test_the_camera_stands_where_what_shows_fills_the_picture():
    extent = (24.0, 24.0)
    core = spot(0, 4, 4, 250, extent)
    assert review.room(core, extent) == pytest.approx((4, 8), abs=0.6)
    # Something wide and faint counts for little, something wide and bright counts.
    assert review.room(np.maximum(core, spot(0, 10, 14, 12, extent)), extent) == pytest.approx((4, 8), abs=1.2)
    assert review.room(np.maximum(core, spot(0, 10, 14, 200, extent)), extent)[0] > 12
    # It does not matter on which side it is, and the camera never stands farther away than the effect reaches.
    assert review.room(spot(-9, 4, 2, 250, extent), extent)[0] == pytest.approx(11, abs=0.6)
    assert review.room(np.full(review.TINY[::-1], 250), (3.0, 2.0)) == (3.0, 2.0)
    assert review.room(np.zeros(review.TINY[::-1]), extent) == extent


def test_pictures_checks_and_people_follow_what_shows(tmp_path, scene):
    scene.middle, scene.shows = True, staticmethod(lambda frame, only, without, daylight: 0.2)
    compiled, _, _ = look(tmp_path, "area_burst")
    far, near = np.subtract(*stage.framing(compiled.header["extent"])), np.subtract(*scene.cameras[(1280, 720)])
    assert np.linalg.norm(near) < 0.6 * np.linalg.norm(far)
    assert scene.cameras[review.SMALL] == scene.cameras[review.WIDE] == scene.cameras[(1280, 720)]
    beside = scene.figures[(1280, 720)]
    assert scene.figures[review.SMALL] == scene.figures[review.WIDE] == beside
    assert max(abs(x) for x, _ in beside) < 0.6 * compiled.header["extent"][0]


def test_the_look_of_a_design_that_is_to_be_changed_is_that_of_its_review(tmp_path, scene):
    scene.middle, scene.shows = True, staticmethod(lambda frame, only, without, daylight: 0.2)
    compiled, _, seen = look(tmp_path, "area_burst")
    near = scene.cameras[review.WIDE]
    scene.cameras.clear()
    rows = review.moments(compiled)
    assert scene.cameras[review.WIDE] == near and [round(at * review.FPS) for at, _ in rows] == review.key_frames(compiled.header)
    assert [Image.open(io.BytesIO(data)).size for _, data in rows] == [review.WIDE] * len(rows) and seen["keyFrames"]


def test_nothing_to_see_blocks_and_an_abrupt_end_is_reported(tmp_path, scene):
    scene.shows = staticmethod(lambda frame, only, without, daylight: 0.0)
    _, _, seen = look(tmp_path, "area_burst")
    assert seen["blocked"] and "NOTHING_SEEN" in {i["code"] for i in seen["issues"]}
    scene.shows = staticmethod(lambda frame, only, without, daylight: 0.5)
    _, _, seen = look(tmp_path, "area_burst")
    assert not seen["blocked"] and "CUT_OFF" in {i["code"] for i in seen["issues"]}


@pytest.mark.parametrize("reach, told", [(0, False), (9, True)])
def test_gas_that_stands_at_the_sides_of_its_box_is_a_problem(tmp_path, scene, monkeypatch, reach, told):
    """Measured on the recording itself, so neither the name of a layer nor its words play a part."""
    monkeypatch.setattr(gas, "CELLS", 40_000)
    monkeypatch.setattr(gas, "simulate", lambda run: recorded(run, burning(run["grid"], reach)))
    graph = design(FLAME)
    seen = review.capture(compile_design(copy.deepcopy(graph)), tmp_path, layers=graph["layers"])
    assert [i["layerId"] for i in seen["issues"] if i["code"] == "GAS_AT_SIDES"] == ["gas"] * told


def test_the_dearest_moment_is_named_with_the_layers_that_cost_the_most(tmp_path, scene):
    """Counted, so what a layer is called plays no part. 1 of 255 is the darkest step there is: 2.5 reads."""
    compiled, graph, seen = look(tmp_path, "area_burst")
    assert seen["cost"]["milliseconds"] == pytest.approx(2.49 * 1920 * 1080 * review.READ, abs=0.005) and not told(seen)
    layers = [x["id"] for x in graph["layers"] if x["kind"] not in ("light", "shake")]
    moment = seen["keyFrames"][3]
    levels = {None: 90, layers[2]: 70, layers[0]: 60, layers[1]: 40}
    scene.reads = staticmethod(lambda frame, only: levels.get(only, 1) if frame == moment else 1)
    _, _, seen = look(tmp_path, "area_burst")
    (issue,) = told(seen)
    names = {x["id"]: x["name"] for x in graph["layers"]}
    assert issue["layerId"] == layers[2] and str(round(moment / review.FPS, 1)) in issue["what"]
    where = [issue["what"].index(f"「{names[i]}」") for i in (layers[2], layers[0], layers[1])]
    assert where == sorted(where) and seen["cost"]["milliseconds"] > review.ALLOWED


def told(seen):
    return [i for i in seen["issues"] if i["code"] == "COSTLY"]


def burning(grid, reach):
    """A column of gas in the middle of the box, `reach` voxels wider than one voxel to every side."""
    x, y, z = grid
    out = np.zeros((z, y, x), "<u2")
    out[max(0, z // 2 - reach):z // 2 + reach + 1, :, max(0, x // 2 - reach):x // 2 + reach + 1] = 30000
    return out


def test_people_on_a_stage_can_be_left_out_of_single_pictures(page_browser):
    """Drawn for real: a stage that was opened with two people shows none of them where a picture asks for none."""
    effect = lambda: stage.Effect(compile_design(json.loads((FIXTURES / "shield.json").read_text(encoding="utf-8"))["graph"]).pack())
    view = dict(eye=(0, 1.5, 7), target=(0, 1, 0))
    take = lambda shot, **options: np.asarray(Image.open(io.BytesIO(shot(-1, 240, 135, **options))).convert("RGB"), int)
    with stage.stage(effects=[effect()], figures=((1.5, 0.4), (-1.5, -0.4)), **view) as shot:
        both, none, one, again = take(shot), take(shot, figures=()), take(shot, figures=((1.5, 0.4),)), take(shot)
    with stage.stage(effects=[effect()], **view) as shot:
        empty = take(shot)
    assert np.abs(none - empty).max() <= 2 and np.abs(both - again).max() <= 2
    assert (np.abs(both - none).max(-1) > 20).sum() > 1.6 * (np.abs(one - none).max(-1) > 20).sum() > 0


def test_another_design_takes_the_place_of_an_effect_on_an_open_stage(page_browser):
    """Drawn for real: what is put on the stage later looks as if the stage had been opened with it, and the first one is as before after that."""
    first, other = (stage.Effect(compile_design(json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["graph"]).pack()) for name in ("shield", "lightning"))
    view = dict(eye=(0, 1.5, 7), target=(0, 1, 0))
    take = lambda shot: np.asarray(Image.open(io.BytesIO(shot(12, 240, 135))).convert("RGB"), int)
    with stage.stage(effects=[first], **view) as shot:
        before = take(shot)
        shot.change(other)
        changed = take(shot)
        shot.change(first)
        again = take(shot)
    with stage.stage(effects=[other], **view) as shot:
        fresh = take(shot)
    assert np.abs(changed - fresh).max() <= 2 and np.abs(before - again).max() <= 2
    assert (np.abs(changed - before).max(-1) > 20).sum() > 50


def test_disjoint_draws_are_sampled_in_their_own_intervals():
    header = dict(total=120, phases=[dict(id="a", frames=120, repeats=1)])
    assert review._layer_frames(header, [("a", dict(first=1, frames=110, intervals=[[1, 1], [110, 110]]))]) == [1, 110]


def test_explicit_reference_crops_and_unaligned_metrics(tmp_path, scene):
    from test_workflow_vfx_graph import match

    image = Image.new("RGB", (240, 120), (10, 10, 10))
    image.paste((200, 200, 200), (0, 0, 60, 60))
    image.save(tmp_path / "source.png")
    limits = {"position": 0.05, "brightness": 0.05, "shape": 0.05}
    left = match(part=[0, 0, 0.5, 1], limits=limits)
    right = match(frame=3, part=[0.5, 0, 1, 1], limits=limits)
    _, _, seen = look(tmp_path, checks=[left, right], stills={1: str(tmp_path / "source.png")})
    bad, good = seen["checks"]
    assert bad["status"] == "failed" and bad["frame"] == 3
    assert good["status"] == "passed" and set(good["measured"]) == set(limits)
    assert bad["alignment"] == "none" and bad["rawOffsetPx"][0] < 0
    assert Path(good["path"]).is_file() and Path(bad["path"]).is_file()


def test_playback_profile_never_substitutes_submit_time_for_gpu_time(monkeypatch):
    @contextlib.contextmanager
    def measured(*, effects, **params):
        def capture():
            pass

        def profile(frames, size):
            assert size == review.WIDE
            return {"samples": [{"frame": f, "submitMs": 1, "gpuMs": None if len(effects) == 1 and f == 3 else len(effects)}
                                for f in frames]}

        capture.profile = profile
        yield capture

    monkeypatch.setattr(stage, "stage", measured)
    compiled = compile_design(json.loads((FIXTURES / "melee_slash.json").read_text(encoding="utf8"))["graph"])
    counts = [{"instances": n} for n in (1, 10, 30)]
    runs = review.profile(compiled, [3, 6], {"counts": counts, "budgetMs": 15}, lambda: None)["runs"]
    assert [r["overBudget"] for r in runs] == [None, False, True]
    assert [r["gpuP95Ms"] for r in runs] == [None, 10, 30]
    assert all(r["overBudget"] is None for r in review.profile(compiled, [3, 6], {"counts": counts}, lambda: None)["runs"])


def test_reference_layer_respects_the_last_tail_and_gaps():
    phase = dict(frames=3, repeats=1, loop=False)
    header = dict(phases=[dict(phase, tail=2, draws=[dict(type="instances", layer="out", first=1, frames=5,
                                                          intervals=[[1, 1], [4, 5]])]),
                          dict(phase, tail=0, draws=[dict(type="instances", layer="in", first=0, frames=3)])])
    assert against.there(header, 2) == []
    assert against.there(header, 3) == ["in"]
    assert against.there(header, 5) == ["out", "in"]
