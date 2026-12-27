"""How far one film is from another, with films made of squares."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from core_daemon import const
from core_daemon.vfx import against, compare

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


def far(reference, current, ground=30, *, on=None, quiet=None):
    """`on` is the ground of the current film where it is another one, `quiet` the squares of the reference without the effect."""
    on = ground if on is None else on
    return against.distance(seen(reference, ground), seen(current, on), list(range(COUNT)), Image.fromarray(picture(ground=on)),
                            None if quiet is None else Image.fromarray(picture(*quiet, ground=ground)))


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
    assert far(NOTHING, NOTHING) == {"value": 0.0, "parts": {"brightness": 0.0, "colour": 0.0, "change": 0.0}}


@pytest.mark.parametrize("worse", [{"later": 0.2}, {"aside": 0.12}, {"colour": (120, 80, 40)}, {"colour": (90, 180, 235)}, {"side": 0.12}, {"goes": -0.1}])
def test_whatever_is_worse_makes_the_distance_larger_and_is_nearer_than_nothing(worse):
    away = far(event(), event(**worse))
    assert 3 < away["value"] < 90
    assert away["value"] == pytest.approx(sum(away["parts"].values()), abs=0.3)


def test_the_farther_something_is_off_the_larger_is_the_distance():
    for key, steps in {"later": (0.07, 0.2, 0.5), "aside": (0.05, 0.12, 0.3), "side": (0.2, 0.15, 0.08)}.items():
        values = [far(event(), event(**{key: step}))["value"] for step in steps]
        assert values == sorted(values) and values[0] < 0.8 * values[-1], key


def test_what_is_there_a_little_off_is_nearer_than_what_is_missing():
    """Many small things of the right kind, each at another place than in the reference."""
    def small(seed, much=1.0):
        places = np.random.default_rng(seed).uniform(0.15, 0.45, (24, 2))
        return lambda t: [(x, y, 0.03, tuple(int(30 + (c - 30) * much) for c in (240, 160, 80))) for x, y in places] if 0.4 <= t < 1.1 else []

    others, faint = far(small(1), small(2))["value"], far(small(1), small(1, 0.35))["value"]
    assert others < faint - 5 and others < 0.4 * far(small(1), NOTHING)["value"]


def test_a_bright_core_is_not_the_same_as_as_much_light_all_over():
    """Both send out as much light and lie at the same place."""
    core = lambda size: lambda t: [(0.3, 0.13, 0.3, (90, 90, 90)), (0.45 - size / 2, 0.28 - size / 2, size, (250, 250, 250))] if 0.4 <= t < 1.1 else []
    even = lambda t: [(0.3, 0.13, 0.3, (133, 133, 133))] if 0.4 <= t < 1.1 else []
    assert far(core(0.156), even)["value"] > 3 * far(core(0.156), core(0.14))["value"]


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


def test_what_is_missing_in_a_quiet_moment_is_not_lost_beside_a_loud_one():
    """A small light for a second, then something large. Without the light the film is farther away than with a light that is a little off."""
    loud = lambda t: [(0.1, 0.05, 0.45, (250, 240, 220))] if t >= 1.1 else []
    light = lambda aside: lambda t: [(0.6 + aside, 0.1, 0.12, (200, 120, 50))] if t < 1.1 else loud(t)
    other = lambda aside: lambda t: [(left + 0.04, top, side, colour) for left, top, side, colour in light(aside)(t)]
    assert far(light(0), other(0))["value"] < far(light(0), lambda t: [(left + 0.04, top, side, colour) for left, top, side, colour in loud(t)])["value"] - 5


def test_something_that_lives_on_the_same_place_all_the_time_agrees_when_it_flickers_at_other_moments():
    light = lambda phase: lambda t: [(0.35, 0.12, 0.3, tuple(int(v * (0.9 + 0.1 * np.sin(9 * t + phase))) for v in (230, 190, 120)))]
    assert far(light(0), light(2))["value"] < 15 < 60 < far(light(0), NOTHING)["value"]


def test_a_film_of_one_picture_has_a_distance_too():
    one, other = (against.watched([(0.0, picture((0.3, 0.1, 0.3, colour)))]) for colour in ((230, 150, 60), (60, 30, 20)))
    away = against.distance(one, other, [0], Image.fromarray(picture()))
    assert away["parts"]["change"] == 0 and 20 < away["value"] < 100


def test_the_moments_that_are_shown_have_as_much_new_of_the_differences_as_they_can():
    def one(begin, end, moment, weight):
        return compare.Difference(["darker"], (slice(begin, end), slice(0, 1), slice(0, 1)), weight, moment)

    # The first two are seen together at 12, the third and the fourth together at 40; the last one lies between them.
    found = [one(0, 20, 5, 9.0), one(10, 15, 12, 6.0), one(38, 44, 41, 4.0), one(39, 41, 40, 3.0), one(25, 27, 26, 1.0)]
    assert against._worst(found) == [(12, 0), (40, 2), (26, 4)]
    assert against._worst([]) == []


def test_with_a_few_moments_a_flash_counts_as_much_as_with_all_of_them():
    """Whatever moment it comes at. Evenly spaced moments miss it or take it for something that lasts."""
    empty, room, off = Image.fromarray(picture()), 12, {"evenly": [], "telling": []}
    steady = lambda t: [(0.05, 0.3, 0.1, (90, 90, 90))]
    without = seen(steady)
    for start in (12, 13, 14, 15):  # the evenly spaced moments are four pictures apart
        flash = [(0.4, 0.15, 0.24, (240, 160, 80))]
        reference = seen(lambda t: steady(t) + (flash if start <= round(t * 30) < start + 3 else []))
        value = lambda chosen: against.distance(reference, against.Seen(*([held[i] for i in chosen] for held in (without.seconds, without.cells)), None), chosen, empty)["value"]
        for way, chosen in (("evenly", against.evenly(COUNT, room)), ("telling", against.telling(reference, room))):
            assert len(chosen) == room and chosen[0] == 0 and chosen[-1] == COUNT - 1
            off[way].append(abs(value(chosen) - value(list(range(COUNT)))))
    assert max(off["telling"]) < 0.5 * max(off["evenly"]) and np.mean(off["telling"]) < 0.5 * np.mean(off["evenly"]), off


def test_a_film_in_which_nothing_changes_is_seen_at_even_moments():
    still = seen(lambda t: [(0.3, 0.2, 0.2, (200, 200, 200))])
    chosen = against.telling(still, 9)
    assert len(chosen) == 9 and chosen[0] == 0 and chosen[-1] == COUNT - 1 and set(np.diff(chosen)) <= {5, 6}, chosen
    assert against.telling(still, COUNT + 5) == list(range(COUNT))
    assert against.telling(against.Seen(still.seconds[:1], still.cells[:1], None), 9) == [0]


def test_movements_are_only_compared_when_both_films_have_enough_pictures():
    goes = lambda pace: lambda t: [(0.1 + pace * t, 0.2, 0.12, (230, 160, 90))]
    reference, current = seen(goes(0.4)), seen(goes(-0.1))
    both = against.motion(reference, current)
    assert both["moves"] and all({"reference", "current"} <= set(row) for row in both["moves"])
    few = against.watched((i / 30, picture(*goes(-0.1)(i / 30))) for i in range(0, COUNT, 8))
    alone = against.motion(reference, few)
    assert alone["moves"] and all("moves" in row and "current" not in row for row in alone["moves"]) and set(alone["changes"]) == {"reference", "current"}


def test_the_place_of_the_reference_is_no_difference_once_it_is_known():
    """Something large and bright stands beside a small thing that comes and goes, on a ground that is darker than the stage."""
    stands = (0.02, 0.05, 0.3, (200, 190, 180))
    small = lambda t: [(0.65, 0.3, 0.12, (12, 12, 12))] if 0.3 < t < 0.9 else []
    reference = lambda t: [stands, *small(t)]
    known = lambda current: far(reference, current, 60, on=80, quiet=[stands])["value"]
    late = lambda t: small(t - 0.4)
    assert known(small) < 15 < 40 < known(late) and known(NOTHING) > 60
    unknown = lambda current: far(reference, current, 60, on=80)["value"]
    assert unknown(small) > 50 and unknown(small) < unknown(late), "while nobody knows the place it counts, and what is worse is still farther away"


def test_the_effect_is_not_taken_for_the_place_when_it_is_there_all_the_time():
    glows = lambda t: [(0.35, 0.12, 0.3, (230, 190, 120))]
    assert far(glows, NOTHING)["value"] == pytest.approx(100, abs=0.2) and far(glows, NOTHING, on=45)["value"] > 80 and far(glows, glows)["value"] == 0


class Slow:
    """A computer that takes `each` seconds for a picture, on a clock of its own. The effect covers more in every frame, and every layer some of it."""

    header = {"total": 45, "phases": [{"frames": 45, "repeats": 1, "tail": 0, "loop": False,
                                       "draws": [{"type": "quad", "layer": f"layer{i}", "first": 0, "frames": 45} for i in range(6)]}]}

    def __init__(self, monkeypatch, each):
        self.now, self.each, self.shots = 0.0, each, []
        monkeypatch.setattr(against.time, "monotonic", lambda: self.now)

    def __call__(self, frame, size, camera, **options):
        self.now += self.each
        self.shots.append((frame, size, options))
        out = Image.new("RGB", size, (30, 30, 30))
        if frame < 45:
            out.paste((240, 160, 80), (0, 0, size[0] // 3, size[1] // 2 if options.get("without") is None else size[1] // 4))
        return out


def held(tmp_path, monkeypatch, each, **options):
    path, still = tmp_path / "film.mp4", tmp_path / "still.png"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (WIDE, HIGH))
    for i in range(COUNT):
        video.write(picture((0.05 + 0.01 * i, 0.1, 0.2, (90, 200, 220)), (0.7, 0.35, 0.2, (200, 60, 60) if i > 20 else (30, 30, 30)))[..., ::-1])
    video.release()
    Image.fromarray(picture()).save(still)
    computer, said = Slow(monkeypatch, each), []
    view = {"part": [0, 0, 1, 1], "down": 20, "width": 6, "aim": 1, "quiet": None}
    out = against.hold(against.Film(str(path), [(0.0, str(still)), (0.7, str(still)), (1.2, str(still))]), view, computer.header, computer, log=said.append, **options)
    return computer, out, said


def test_a_fast_computer_looks_at_everything_and_a_slow_one_at_less_in_the_same_time(tmp_path, monkeypatch):
    room = const.const("wait.effect_film")
    fast, everything, said = held(tmp_path, monkeypatch, 0.02)
    assert len(everything.moments) > 10 and everything.layers and everything.shown and not any("不够" in text or "一帧要" in text for text in said)
    assert fast.now < 0.1 * room
    slow, less, said = held(tmp_path, monkeypatch, room / 60)
    assert slow.now < 1.2 * room and len(slow.shots) < 0.6 * len(fast.shots)
    assert less.distance and less.told and less.shown and [m.seconds for m in less.moments if m.telling] == [0.0, 0.7, 1.2]
    assert len(less.layers) < len(everything.layers) or len(less.moments) < len(everything.moments)
    assert any("一帧要" in text for text in said) and any("不够" in text and "逐帧比较" in text for text in said)


def test_a_stretch_that_was_asked_for_is_filmed_on_a_slow_computer_too(tmp_path, monkeypatch):
    slow, out, said = held(tmp_path, monkeypatch, const.const("wait.effect_film") / 60, asked=[[0.9, 1.1]])
    asked = [m.seconds for m in out.moments if not m.telling and 0.9 <= m.seconds <= 1.1]
    assert len(asked) >= 3 and slow.now < 1.2 * const.const("wait.effect_film") and any("不够" in text for text in said)


def test_a_share_of_the_time_is_what_one_of_several_films_has(tmp_path, monkeypatch):
    each = const.const("wait.effect_film") / 60
    whole, half = (held(tmp_path, monkeypatch, each, share=share)[0].now for share in (1.0, 0.5))
    assert half < 0.75 * whole


def test_people_who_show_the_size_are_in_no_picture_that_is_counted_or_marked(tmp_path, monkeypatch):
    fast, _, _ = held(tmp_path, monkeypatch, 0.02)
    without = {size for _, size, options in fast.shots if options.get("figures") == ()}
    assert {max(size) for size in without} == {against.movement.WIDE, against.LARGE}
    assert not any(max(size) in (against.movement.WIDE, against.LARGE) and options.get("figures") != () for _, size, options in fast.shots)


def test_the_distance_to_several_films_is_the_mean_and_none_without_one():
    assert against.together([]) is None
    one, two = ({"value": value, "parts": {"brightness": value}} for value in (10.0, 30.0))
    assert against.together([one, two]) == {"value": 20.0, "parts": {"brightness": 20.0}}


@pytest.mark.parametrize("film, known, wanted", [
    ([30, 30, 200, 210, 220, 180, 170, 160, 150, 140], None, 30),  # an effect lights the place up most of the time
    ([0, 80, 80, 80, 80, 80, 80, 80, 80, 80], None, 80),  # it is cut to black for a moment
    ([30, 30, 200, 210, 220, 180, 170, 160, 150, 140], 60, 60)])  # somebody knows what the place looks like
def test_the_light_of_the_stage_is_that_of_the_place_and_not_of_the_effect(film, known, wanted):
    shade = lambda level: Image.new("RGB", (64, 36), (level,) * 3)
    seen = against.watched((i / 10, np.asarray(shade(level))) for i, level in enumerate(film))
    light = against._light(seen, known and shade(known), lambda daylight: shade(round(100 + 100 * daylight)))
    assert light == pytest.approx(wanted / 100 - 1, abs=0.02)
