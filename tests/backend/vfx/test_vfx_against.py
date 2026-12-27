"""What comes out when a film is held against another, with films made of squares."""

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


def test_the_moments_that_are_shown_have_as_much_new_of_the_differences_as_they_can():
    def one(begin, end, moment, weight):
        return compare.Difference(["darker"], (slice(begin, end), slice(0, 1), slice(0, 1)), weight, moment)

    # The first two are seen together at 12, the third and the fourth together at 40; the last one lies between them.
    found = [one(0, 20, 5, 9.0), one(10, 15, 12, 6.0), one(38, 44, 41, 4.0), one(39, 41, 40, 3.0), one(25, 27, 26, 1.0)]
    assert against._worst(found) == [(12, 0), (40, 2), (26, 4)]
    assert against._worst([]) == []


def test_movements_are_only_compared_when_both_films_have_enough_pictures():
    goes = lambda pace: lambda t: [(0.1 + pace * t, 0.2, 0.12, (230, 160, 90))]
    reference, current = seen(goes(0.4)), seen(goes(-0.1))
    both = against.motion(reference, current)
    assert both["moves"] and all({"reference", "current"} <= set(row) for row in both["moves"])
    few = against.watched((i / 30, picture(*goes(-0.1)(i / 30))) for i in range(0, COUNT, 8))
    alone = against.motion(reference, few)
    assert alone["moves"] and all("moves" in row and "current" not in row for row in alone["moves"]) and set(alone["changes"]) == {"reference", "current"}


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
    assert less.told and less.shown and [m.seconds for m in less.moments if m.telling] == [0.0, 0.7, 1.2]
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


@pytest.mark.parametrize("film, known, wanted", [
    ([30, 30, 200, 210, 220, 180, 170, 160, 150, 140], None, 30),  # an effect lights the place up most of the time
    ([0, 80, 80, 80, 80, 80, 80, 80, 80, 80], None, 80),  # it is cut to black for a moment
    ([30, 30, 200, 210, 220, 180, 170, 160, 150, 140], 60, 60)])  # somebody knows what the place looks like
def test_the_light_of_the_stage_is_that_of_the_place_and_not_of_the_effect(film, known, wanted):
    shade = lambda level: Image.new("RGB", (64, 36), (level,) * 3)
    seen = against.watched((i / 10, np.asarray(shade(level))) for i, level in enumerate(film))
    light = against._light(seen, known and shade(known), lambda daylight: shade(round(100 + 100 * daylight)))
    assert light == pytest.approx(wanted / 100 - 1, abs=0.02)
