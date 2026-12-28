"""How a film changes and moves, with films made of squares on a plain or a speckled ground."""

from __future__ import annotations

import numpy as np
import pytest

from core_daemon.vfx import movement

HIGH, WIDE = 135, 240
SPECKLES = np.random.default_rng(1).integers(20, 90, (HIGH // 5 + 1, 2 * WIDE // 5, 1), np.uint8).repeat(5, 0).repeat(5, 1).repeat(3, 2)


def film(count, *squares, ground=None, rate=30):
    """`squares`: functions of the second that give (left, top, side as shares of the width, brightness) or None."""
    for i in range(count):
        t = i / rate
        picture = np.full((HIGH, WIDE, 3), 30, np.uint8) if ground is None else ground(t).copy()
        for square in squares:
            if one := square(t):
                left, top, side, level = one
                x, y, s = (round(v * WIDE) for v in (left, top, side))
                picture[y : y + s, x : x + s] = level
        yield t, picture


def run(*args, **options):
    return movement.follow(film(*args, **options))


def test_what_grows_and_fades_is_told_with_its_times():
    grown = lambda t: (0.5 - s / 2, 0.28 - s / 2, s, 220) if (s := 0.4 * min(max(0, t - 0.5) / 0.2, max(0, 2.0 - t) / 0.8, 1)) > 0.01 else None
    (one,) = movement.changes(run(90, grown))
    assert one["begins"] == pytest.approx(0.57, abs=0.07) and one["strongest"] == pytest.approx(0.7, abs=0.05) and one["ends"] == pytest.approx(1.8, abs=0.15)
    assert one["from"]["covers"] == 0 and one["to"]["covers"] == pytest.approx(0.16 / 0.5625, abs=0.04) and one["to"]["brightness"] > 0.8


@pytest.mark.parametrize("level, ground", [(230, 30), (10, 200)])
def test_two_changes_after_each_other_are_two_whether_bright_or_dark(level, ground):
    on = lambda t: (0.2, 0.1, 0.3, level) if 0.5 <= t < 0.8 or 1.5 <= t < 2 else None
    rows = movement.changes(run(90, on, ground=lambda t: np.full((HIGH, WIDE, 3), ground, np.uint8)))
    assert [(row["begins"], row["ends"]) for row in rows] == [(pytest.approx(0.5, abs=0.04), pytest.approx(0.8, abs=0.04)), (pytest.approx(1.5, abs=0.04), pytest.approx(2, abs=0.04))]
    assert all(row["to"]["centre"] == [pytest.approx(-0.15, abs=0.02), pytest.approx(0.03, abs=0.02)] for row in rows)


def test_a_still_film_has_neither_changes_nor_movement():
    track = run(30, ground=lambda t: SPECKLES[:HIGH, :WIDE])
    assert movement.changes(track) == [] and movement.moves(track, most=4) == [] and movement.camera(track) == []


def test_where_to_and_how_fast_something_moves():
    right, up = lambda t: (0.1 + 0.5 * t, 0.05, 0.08, 230), lambda t: (0.7, 0.45 - 0.3 * t, 0.08, 230)
    rows = movement.moves(run(36, right, up), most=4)
    assert any(row["moves"] == [pytest.approx(0.5, abs=0.06), pytest.approx(0, abs=0.05)] and row["up"][1] > 0.1 for row in rows)
    assert any(row["moves"] == [pytest.approx(0, abs=0.05), pytest.approx(0.3, abs=0.05)] and row["across"][0] > 0.1 for row in rows)


def test_a_film_with_fewer_pictures_a_second_that_were_shown_twice_moves_as_fast():
    pictures = [picture for _, picture in film(18, lambda t: (0.1 + 0.5 * t, 0.2, 0.1, 230), rate=15)]
    first, *_ = movement.moves(movement.follow((i / 30, pictures[i // 2]) for i in range(36)), most=2)
    assert first["moves"][0] == pytest.approx(0.5, abs=0.07)


def test_the_movement_of_the_camera_is_not_that_of_the_effect():
    ground = lambda t: SPECKLES[:HIGH, round(0.4 * t * WIDE) :][:, :WIDE]
    track = run(36, ground=ground)
    (one,) = movement.camera(track)
    assert one["goes"][0] == pytest.approx(-0.4 * 35 / 30, abs=0.05) and one["seconds"] == [0, pytest.approx(1.17, abs=0.05)]
    assert movement.moves(track, most=4) == []
    # What stands still in the picture goes along with the camera: it moves against the place.
    rows = movement.moves(run(36, lambda t: (0.4, 0.2, 0.15, 230), ground=ground), most=4)
    assert rows and all(row["moves"][0] > 0.1 and -0.2 < row["across"][0] < row["across"][1] < 0.2 for row in rows)


def test_local_texture_motion_is_not_a_pan_when_it_is_the_only_trackable_part():
    def local(t):
        p = np.full((HIGH, WIDE, 3), 30, np.uint8)
        x = round(t * WIDE * 0.4)
        p[27:108, 65:175] = SPECKLES[:81, x:x + 110]
        return p

    track = run(24, ground=local)
    assert movement.camera(track) == []
    assert any(r["moves"][0] == pytest.approx(-0.4, abs=0.07) for r in movement.moves(track, most=4))


def test_pan_distance_survives_repeated_frames_and_the_unseen_border_is_not_an_effect():
    frames = [SPECKLES[:HIGH, x:x + WIDE] for x in range(0, 90, 6)]
    twice = movement.follow((i / 30, frames[i // 2]) for i in range(2 * len(frames)))
    pan, = movement.camera(twice)
    assert pan["goes"][0] == pytest.approx(-84 / WIDE, abs=0.02)
    assert twice.covers.max() < 0.03
    assert movement.moves(twice, most=4) == []


def test_a_camera_that_shakes_goes_a_long_way_and_comes_back():
    where = lambda t: round(30 + 12 * np.sin(20 * t)) if 0.3 < t < 1 else 30
    (one,) = movement.camera(run(45, ground=lambda t: SPECKLES[:HIGH, where(t) :][:, :WIDE]))
    assert one["way"] > 0.2 and abs(one["goes"][0]) < 0.03 and 0.2 < one["seconds"][0] < 0.45 and 0.9 < one["seconds"][1] < 1.1


def test_two_films_are_held_against_each_other_where_they_move_differently():
    at = lambda speed: lambda t: (0.1 + speed * t, 0.2, 0.12, 230)
    fast, slow = run(30, at(0.6)), run(30, at(0.3))
    first, *_ = movement.moves(fast, slow, most=4)
    assert first["reference"]["moves"][0] == pytest.approx(0.6, abs=0.1) and first["current"]["moves"][0] == pytest.approx(0.3, abs=0.1)
    assert movement.moves(fast, fast, most=4) == []


def test_a_long_film_is_told_in_as_few_words_as_a_short_one():
    track = run(1500, lambda t: (0.1 + 0.02 * t % 0.6, 0.2, 0.12, 230) if t < 40 else None)
    assert len(movement.changes(track)) <= 2 and len(movement.moves(track, most=6)) <= 6


def test_a_small_and_faint_thing_that_comes_and_goes_is_a_change_and_noise_is_none():
    faint = lambda t: (0.4, 0.2, 0.07, 42) if 0.5 <= t < 1.2 else None
    (one,) = movement.changes(run(60, faint))
    assert one["begins"] == pytest.approx(0.5, abs=0.05) and one["ends"] == pytest.approx(1.2, abs=0.05) and 0 < one["to"]["covers"] < 0.02
    noise = np.random.default_rng(5)
    trembling = lambda t: np.clip(SPECKLES[:HIGH, :WIDE] + noise.normal(0, 5, (HIGH, WIDE, 3)), 0, 255).astype(np.uint8)
    assert movement.changes(run(60, ground=trembling)) == []
