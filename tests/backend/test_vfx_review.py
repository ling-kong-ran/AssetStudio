"""What the review measures and which pictures it makes, with a stage that draws plain squares instead of a browser."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import gas, measure, review, stage
from core_daemon.vfx.compile import compile_design
from test_vfx_gas import FLAME, design, own_folder  # noqa: F401  (gas is kept in a folder of the test)

FIXTURES = Path(__file__).parents[1] / "fixtures/vfx"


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


def test_every_moment_of_a_reference_stands_above_the_same_moment_of_the_effect(tmp_path, scene):
    reference = tmp_path / "reference.png"
    Image.new("RGB", (100, 50), (0, 0, 250)).save(reference)
    compiled, _, seen = look(tmp_path, references=[(0.0, str(reference)), (0.5, str(reference)), (500.0, str(reference))])
    assert compiled.header["total"] > 15 and 15 in scene.calls
    assert [row["seconds"] for row in seen["pairs"]] == [0.0, 0.5, 500.0]
    during, after = (np.asarray(Image.open(seen["pairs"][i]["path"])) for i in (1, 2))
    assert during.shape == (320 + 4 + 360, 640, 3)
    assert tuple(during[10, 10]) == (0, 0, 250) and tuple(during[334, 10]) == (200, 200, 200)
    assert tuple(after[334, 10]) == (10, 10, 10), "an effect that is over leaves the empty stage"
    assert Path(seen["comparePath"]).is_file()


def test_the_effect_is_filmed_as_the_reference_was(tmp_path, scene):
    reference = tmp_path / "reference.png"
    Image.new("RGB", (200, 100)).save(reference)
    look(tmp_path, references=[(0.0, str(reference))], view={"part": [0, 0, 1, 1], "down": 30, "width": 8, "aim": 1})
    eye, target = scene.cameras[(640, 320)]
    away = np.linalg.norm(np.subtract(eye, target))
    # The picture covers eight metres at the target, twice as wide as high, and looks thirty degrees down.
    assert 2 * away * np.tan(np.radians(stage.FOV / 2)) == pytest.approx(4)
    assert target == (0.0, 1, 0.0) and (eye[1] - 1) / away == pytest.approx(0.5)
    upright = tmp_path / "upright.png"
    Image.new("RGB", (100, 200)).save(upright)
    look(tmp_path, references=[(0.0, str(upright))], view={"part": [0, 0, 1, 1], "down": 0, "width": 2, "aim": 1})
    assert (320, 640) in scene.cameras


def test_only_the_wanted_part_of_a_reference_is_compared_and_counted(tmp_path, scene):
    """Two pictures side by side under a black bar, of which the right one shows the effect."""
    reference, picture = tmp_path / "reference.png", Image.new("RGB", (400, 120))
    picture.paste((0, 250, 0), (0, 20, 200, 120))
    picture.paste((0, 0, 250), (200, 20, 400, 120))
    picture.save(reference)
    _, _, seen = look(tmp_path, references=[(0.0, str(reference))], view={"part": [0.5, 1 / 6, 1, 1], "down": 30, "width": 8, "aim": 1})
    (pair,) = seen["pairs"]
    shown = np.asarray(Image.open(pair["path"]))
    assert shown.shape == (320 + 4 + 320, 640, 3) and (shown[:318] == (0, 0, 250)).all(), "neither the bar nor the other picture"
    assert pair["measured"]["reference"]["colour"] == "#0000fa" and pair["measured"]["current"] == measure.picture(Image.fromarray(shown[324:]))
    eye, target = scene.cameras[(640, 320)]
    away = np.linalg.norm(np.subtract(eye, target))
    assert 2 * away * np.tan(np.radians(stage.FOV / 2)) == pytest.approx(4), "the eight metres are those of the part"


def test_without_a_reference_video_there_is_nothing_to_compare(tmp_path, scene):
    _, _, seen = look(tmp_path)
    assert seen["pairs"] == [] and seen["comparePath"] is None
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
    monkeypatch.setattr(gas, "simulate", lambda run: [burning(run["grid"], reach)] * (run["physics"]["frames"] + run["physics"]["overlap"]))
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
