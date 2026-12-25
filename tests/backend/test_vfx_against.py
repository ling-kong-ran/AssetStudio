"""How far one film is from another, with films made of squares."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import against

HIGH, WIDE, COUNT = 135, 240, 45


def picture(*squares, ground=30):
    """`squares`: (left, top, side as shares of the width, colour)."""
    out = np.full((HIGH, WIDE, 3), ground, np.uint8)
    for left, top, side, colour in squares:
        x, y, s = (round(v * WIDE) for v in (left, top, side))
        out[max(0, y) : y + s, max(0, x) : x + s] = colour
    return out


def seen(draw, ground=30):
    """`draw(seconds)` gives the squares of a picture."""
    return against.watched((i / 30, picture(*draw(i / 30), ground=ground)) for i in range(COUNT))


def far(reference, current, ground=30):
    return against.distance(seen(reference, ground), seen(current, ground), list(range(COUNT)), Image.fromarray(picture(ground=ground)))


def event(*, later=0.0, aside=0.0, colour=(240, 160, 80), side=0.24, goes=0.3):
    """Something that comes, moves to the right and goes."""
    return lambda t: [(0.3 + aside + goes * (t - 0.4), 0.15, side, colour)] if 0.4 <= t - later < 1.1 else []


NOTHING = lambda t: []


@pytest.mark.parametrize("ground", [30, 170])
def test_the_same_film_is_at_no_distance_and_one_that_shows_nothing_is_entirely_different(ground):
    dark = {"colour": (20, 30, 25)} if ground > 100 else {}
    assert far(event(**dark), event(**dark), ground)["value"] == 0
    assert far(event(**dark), NOTHING, ground)["value"] == pytest.approx(100, abs=0.2)
    assert far(NOTHING, event(**dark), ground)["value"] == pytest.approx(100, abs=0.2)


def test_two_films_that_show_nothing_agree():
    assert far(NOTHING, NOTHING) == {"value": 0.0, "parts": {"brightness": 0.0, "contrast": 0.0, "colour": 0.0, "change": 0.0}}


@pytest.mark.parametrize("worse", [{"later": 0.2}, {"aside": 0.12}, {"colour": (120, 80, 40)}, {"colour": (90, 180, 235)}, {"side": 0.12}, {"goes": -0.1}])
def test_whatever_is_worse_makes_the_distance_larger_and_is_nearer_than_nothing(worse):
    away = far(event(), event(**worse))
    assert 3 < away["value"] < 90
    assert away["value"] == pytest.approx(sum(away["parts"].values()), abs=0.3)


def test_the_farther_something_is_off_the_larger_is_the_distance():
    for key, steps in {"later": (0.07, 0.2, 0.5), "aside": (0.05, 0.12, 0.3), "side": (0.2, 0.15, 0.08)}.items():
        values = [far(event(), event(**{key: step}))["value"] for step in steps]
        assert values == sorted(values) and values[0] < 0.8 * values[-1], key


def test_the_parts_say_what_the_distance_comes_from():
    most = lambda away: max(away["parts"], key=away["parts"].get)
    assert most(far(event(goes=0), event(goes=0, colour=(116, 190, 250)))) == "colour"
    assert most(far(event(goes=0), event(goes=0, colour=(100, 66, 33)))) == "brightness"
    speckled = np.random.default_rng(3).integers(60, 255, (10, 10, 3))
    dots = lambda by: lambda t: [(0.2 + 0.05 * i + by * t, 0.1 + 0.05 * j, 0.03, speckled[i, j]) for i in range(10) for j in range(6)]
    assert most(far(dots(0.15), dots(-0.15))) != "colour" and far(dots(0.15), dots(-0.15))["parts"]["change"] > 3


def test_a_fast_movement_does_not_hide_that_something_is_at_another_place():
    """Something falls fast at the end of both films. At the wrong place or half as fast it is farther away."""
    falls = lambda aside=0.0, pace=1.2: lambda t: [(0.4 + aside, 0.05 + pace * max(0.0, t - 1.2), 0.15, (240, 160, 80))] if t < 1.45 else []
    also = lambda t: [(0.05, 0.4, 0.1, (90, 60, 40))]
    both = lambda one: lambda t: [*also(t), *one(t)]
    reference, right = both(falls(aside=0.04)), far(both(falls(aside=0.04)), both(falls()))["value"]
    assert right < far(reference, both(falls(aside=-0.15)))["value"] and right < far(reference, both(falls(pace=0.4)))["value"]


def test_something_that_lives_on_the_same_place_all_the_time_agrees_when_it_flickers_at_other_moments():
    light = lambda phase: lambda t: [(0.35, 0.12, 0.3, tuple(int(v * (0.9 + 0.1 * np.sin(9 * t + phase))) for v in (230, 190, 120)))]
    assert far(light(0), light(2))["value"] < 15 < 60 < far(light(0), NOTHING)["value"]


def test_a_film_of_one_picture_has_a_distance_too():
    one, other = (against.watched([(0.0, picture((0.3, 0.1, 0.3, colour)))]) for colour in ((230, 150, 60), (60, 30, 20)))
    away = against.distance(one, other, [0], Image.fromarray(picture()))
    assert away["parts"]["change"] == 0 and 20 < away["value"] < 100


def test_the_distance_to_several_films_is_the_mean_and_none_without_one():
    assert against.together([]) is None
    one, two = ({"value": value, "parts": {"brightness": value}} for value in (10.0, 30.0))
    assert against.together([one, two]) == {"value": 20.0, "parts": {"brightness": 20.0}}
