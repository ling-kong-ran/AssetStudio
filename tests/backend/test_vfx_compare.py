"""Where two films differ, with pictures made of squares."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import compare

SIZE = (320, 180)


def scene(*squares, ground=40):
    """A plain picture with squares: (left, top, right, bottom as shares of the picture, colour)."""
    picture = np.full((SIZE[1], SIZE[0], 3), ground, np.uint8)
    for left, top, right, bottom, colour in squares:
        picture[round(top * SIZE[1]) : round(bottom * SIZE[1]), round(left * SIZE[0]) : round(right * SIZE[0])] = colour
    return Image.fromarray(picture)


def found(reference, current, seconds=None):
    a, b = [compare.cells(p) for p in reference], [compare.cells(p) for p in current]
    seconds = seconds or list(range(len(reference)))
    return [compare.told(one, seconds, a, b) for one in compare.differences(a, b, seconds)]


BIG = (0.3, 0.3, 0.7, 0.8, (240, 200, 160))
DARK = (0.42, 0.4, 0.55, 0.7, (20, 15, 10))


def test_two_films_that_agree_have_no_differences():
    film = [scene(BIG), scene(BIG, DARK)]
    assert found(film, film) == []


def test_something_dark_that_is_missing_in_front_of_something_bright_is_found_where_and_when_it_is():
    reference = [scene(BIG), scene(BIG, DARK), scene(BIG, DARK), scene(BIG)]
    first, *_ = found(reference, [scene(BIG)] * 4, [0.0, 0.5, 1.0, 1.5])
    assert "brighter" in first["what"] and first["seconds"] == [0.5, 1.0]
    left, right = first["across"]
    assert left == pytest.approx(-0.08, abs=0.09) and right == pytest.approx(0.05, abs=0.09)
    assert first["reference"]["darkest"] < 0.1 < 0.7 < first["current"]["darkest"]


def test_something_small_and_bright_that_is_missing_is_found_by_its_contrast():
    line = (0.6, 0.2, 0.62, 0.45, (255, 255, 255))
    first, *_ = found([scene(), scene(line), scene()], [scene()] * 3, [0.0, 0.2, 0.4])
    assert "less contrast" in first["what"] and first["seconds"] == [0.2, 0.2]
    assert first["across"][0] <= 0.1 <= 0.12 <= first["across"][1] and first["up"][0] < 0.17 and first["up"][1] > 0.02
    assert first["reference"]["brightest"] > 0.9 > 0.3 > first["current"]["brightest"]


def test_another_colour_of_the_same_brightness_is_told_as_another_colour():
    a, b = (200, 100, 60), (60, 145, 60)  # both as bright
    assert abs(np.dot(a, compare.LUMA) - np.dot(b, compare.LUMA)) < 4
    first, *_ = found([scene((0.3, 0.3, 0.7, 0.8, a))], [scene((0.3, 0.3, 0.7, 0.8, b))])
    assert first["what"] == ["other colour"] and first["reference"]["colour"] != first["current"]["colour"]


def test_the_largest_difference_comes_first_and_the_direction_is_right():
    reference = [scene(BIG, (0.02, 0.05, 0.12, 0.2, (200, 200, 200)))]
    rows = found(reference, [scene()])
    assert rows[0]["what"][0] == "darker" and rows[0]["across"][0] >= -0.27 and rows[0]["across"][1] <= 0.27
    assert any(row["across"][1] <= -0.3 for row in rows[1:]), "the small one follows"
    assert found([scene()], reference)[0]["what"][0] == "brighter"


def test_a_thing_at_another_place_is_missing_there_and_too_much_here():
    here, there = (0.2, 0.4, 0.35, 0.7, (230, 230, 230)), (0.6, 0.4, 0.75, 0.7, (230, 230, 230))
    rows = found([scene(here)], [scene(there)])
    assert {(row["what"][0], row["across"][0] < 0) for row in rows[:2]} == {("darker", True), ("brighter", False)}


@pytest.mark.parametrize("size", [(320, 180), (180, 320), (200, 200)])
def test_places_are_measured_in_widths_from_the_middle(size):
    grey, spot = Image.new("RGB", size, (40, 40, 40)), Image.new("RGB", size, (40, 40, 40))
    side = size[0] // 4
    spot.paste((230, 230, 230), (size[0] - side, 0, size[0], side))
    (row, *_) = found([spot], [grey])
    assert row["across"][1] == 0.5 and row["across"][0] == pytest.approx(0.25, abs=0.09)
    assert row["up"][1] == pytest.approx(size[1] / size[0] / 2, abs=0.02) and row["up"][0] == pytest.approx(row["up"][1] - 0.25, abs=0.09)


def test_the_place_a_film_was_taken_in_counts_once_and_not_at_every_moment():
    """The reference stands in front of a bright wall all the time; for two of ten moments something small is missing."""
    wall, small = (0.0, 0.0, 1.0, 0.3, (120, 120, 120)), (0.4, 0.5, 0.6, 0.75, (240, 240, 240))
    reference = [scene(wall, small) if i in (4, 5) else scene(wall) for i in range(10)]
    rows = found(reference, [scene()] * 10)
    assert rows[0]["what"][0] == "darker" and rows[0]["seconds"] == [4, 5] and rows[0]["up"][1] <= 0.1
    assert rows[1]["seconds"] == [0, 9] and rows[1]["what"][0] == "darker" and rows[1]["up"][1] == pytest.approx(0.28, abs=0.01)


def test_what_covers_another_place_in_the_same_way_is_no_difference():
    cover, wall = (0.0, 0.0, 1.0, 1.0, (240, 240, 240)), (0.0, 0.0, 1.0, 0.5, (120, 120, 120))
    rows = found([scene(wall)] * 6 + [scene(cover)] * 2, [scene()] * 6 + [scene(cover)] * 2)
    assert rows and all(row["seconds"] == [0, 7] for row in rows)


def test_a_moment_that_stands_for_a_long_time_counts_for_more_when_the_usual_is_looked_for():
    assert list(compare.lasts([0.0, 1.0, 1.5])) == [1.0, 0.75, 0.5] and list(compare.lasts([3.0])) == [1.0]
    value = np.array([5.0, 5.0, 5.0, 0.0])
    assert compare.usual(value, np.ones(4)) == 5 and compare.usual(value, np.array([1.0, 1, 1, 9])) == 0
    assert compare.usual(np.array([-3.0, 0, -4]), np.ones(3)) == -3 and compare.usual(np.array([-3.0, 0, 2, 0]), np.ones(4)) == 0


def test_the_difference_picture_is_lighter_where_it_is_too_bright_and_darker_where_it_is_too_dark():
    """Also for eyes that see no colours. Another colour is as light as the grey, but not grey."""
    left, right, middle = (0.02, 0.1, 0.2, 0.4, (230, 230, 230)), (0.8, 0.1, 0.98, 0.4, (230, 230, 230)), (0.4, 0.5, 0.6, 0.9)
    seen = compare.picture(scene(left, (*middle, (200, 100, 60))), scene(right, (*middle, (60, 145, 60))), [("1", (slice(0, 1), slice(0, 2), slice(0, 2)))])
    at = lambda across, up: np.asarray(seen, float)[round(up * SIZE[1]), round(across * SIZE[0])] / 255
    grey, dark, bright, other = at(0.3, 0.8), at(0.11, 0.33), at(0.89, 0.33), at(0.5, 0.7)
    assert np.ptp(grey) < 0.01 and bright @ compare.LUMA > grey @ compare.LUMA + 0.2 and dark @ compare.LUMA < grey @ compare.LUMA - 0.2
    assert other @ compare.LUMA == pytest.approx(grey @ compare.LUMA, abs=0.05) and np.ptp(other) > 0.3
    assert bright[0] > bright[2] and dark[2] > dark[0], "orange and blue"


def test_what_is_too_small_to_count_leaves_the_difference_picture_grey():
    pixels = np.asarray(compare.picture(scene(ground=20), scene(ground=45)), int)
    assert np.ptp(pixels) == 0, "a stage that is a little brighter lies over nothing"
    assert np.ptp(np.asarray(compare.picture(scene(ground=20), scene(ground=45), loud=0.2), int).reshape(-1, 3).mean(0)) > 50, "in a faint film it counts"


def test_how_the_places_differ_is_no_difference_when_both_are_known():
    """The reference has a pillar on a dark ground, the current film an empty brighter stage. The same light falls on both."""
    pillar, light = (0.05, 0.1, 0.2, 0.9, (150, 140, 130)), (0.4, 0.3, 0.7, 0.7)
    reference = [scene(pillar, ground=20), scene(pillar, (*light, (160, 140, 120)), ground=20), scene(pillar, ground=20)]
    lit, empty = scene((*light, (190, 170, 150)), ground=50), scene(ground=50)
    rows = lambda current, places: compare.differences([compare.cells(p) for p in reference], [compare.cells(p) for p in current], [0.0, 0.5, 1.0], places)
    places = compare.cells(reference[0]), compare.cells(empty)
    assert rows([empty, lit, empty], places) == []
    assert rows([empty, lit, empty], (None, places[1])), "while nobody knows the place of the reference its pillar is a difference"
    first = rows([empty] * 3, places)[0]
    assert "darker" in first.what and first.box[0] == slice(1, 2)
    covers = scene((*light, (160, 140, 120)), ground=50)
    assert rows([empty, covers, empty], places) == [], "what covers its place looks alike on every place"
    assert compare.picture(reference[1], lit, places=(reference[0], empty)).getextrema() == compare.picture(empty, empty).getextrema()


def test_a_faint_effect_is_held_to_its_own_strength_and_a_strong_one_is_not():
    """A mist hardly darker than the ground: missing in a film where nothing else happens it is a difference, beside a flash it is none."""
    mist, flash = (0.5, 0.4, 0.75, 0.8, (33, 33, 33)), (0.05, 0.1, 0.3, 0.6, (250, 250, 250))
    seconds = [round(i / 10, 1) for i in range(10)]
    quiet = [scene(mist) if 3 <= i < 7 else scene() for i in range(10)]
    first, *_ = found(quiet, [scene()] * 10, seconds)
    assert first["what"][0] == "brighter" and first["seconds"] == [0.3, 0.6] and first["across"][0] >= -0.01
    loud = [scene(*([mist] if 3 <= i < 7 else []), *([flash] if i == 8 else [])) for i in range(10)]
    assert found(loud, [scene(*([flash] if i == 8 else [])) for i in range(10)], seconds) == []
    assert compare.loudness([[compare.cells(one) for one in quiet]], seconds)["brightness"] < 0.2
    assert compare.loudness([[compare.cells(one) for one in loud]], seconds)["brightness"] == 1
