"""Which pictures of a reference video are shown close together. The videos are made here: squares and plain colours."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from core_daemon.store import Problem
from core_daemon.vfx import film


def written(path, pictures, rate=30):
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, pictures[0].shape[1::-1])
    for picture in pictures:
        video.write(picture)
    video.release()
    return path


def video(count, draw):
    """`draw(i, picture)` changes the dark picture number i."""
    out = []
    for i in range(count):
        picture = np.full((36, 64, 3), 30, np.uint8)
        draw(i, picture)
        out.append(picture)
    return out


def small(count, draw):
    return [film.small(picture) for picture in video(count, draw)]


def square(at, size=8, level=230):
    def draw(i, picture):
        if i in at:
            left = 3 * (i - at.start)
            picture[10 : 10 + size, left : left + size] = level

    return draw


def test_the_stretch_in_which_something_moves_is_shown_picture_by_picture():
    chosen = film.busiest(small(600, square(range(200, 215))), 16)
    assert set(range(200, 212)) <= set(chosen) and len(chosen) <= 16
    late = film.busiest(small(600, square(range(431, 446))), 16)
    assert set(range(431, 443)) <= set(late), "wherever it is"


def test_dark_on_bright_counts_like_bright_on_dark():
    def draw(i, picture):
        picture[:] = 220
        if 100 <= i < 112:
            picture[8:20, 4 * (i - 100) : 4 * (i - 100) + 10] = 20

    assert set(range(100, 110)) <= set(film.busiest(small(300, draw), 16))


def test_something_that_happens_once_is_found_in_a_picture_that_flickers_all_the_time():
    def draw(i, picture):
        picture[:] = 30 + 60 * (i % 2)
        if 900 <= i < 910:
            picture[4 : 12, 5 * (i - 900) : 5 * (i - 900) + 8] = 240

    assert set(range(901, 909)) <= set(film.busiest(small(1800, draw), 16))


def test_pictures_that_look_alike_are_not_shown_twice():
    assert film.busiest(small(300, lambda i, picture: None)) == []
    cut = film.busiest(small(300, lambda i, picture: picture.fill(30 if i < 100 else 180)))
    assert cut == [0, 100], "of a cut one picture before and one after it"
    # Every second picture of this one repeats the one before it.
    held = film.busiest(small(40, lambda i, picture: square(range(0, 40))(i - i % 2, picture)), 32)
    assert len(held) > 8 and all(at % 2 == 0 for at in held)


def test_a_slow_video_is_shown_in_steps_that_can_be_told_apart():
    def draw(i, picture):
        picture[8:28, 0 : 2 + i // 30] = 200

    chosen = film.busiest(small(1800, draw), 32)
    assert 16 < len(chosen) <= 32 and min(b - a for a, b in zip(chosen, chosen[1:])) >= 30


@pytest.mark.parametrize("rate, shown", [(30, 30), (60, 30), (24, 24), (120, 30)])
def test_no_more_pictures_are_read_than_an_effect_shows(tmp_path, rate, shown):
    path = written(tmp_path / "film.mp4", video(rate, lambda i, picture: None), rate)
    times = [seconds for seconds, _ in film.frames(path)]
    assert len(times) == shown and times[0] == 0
    assert np.diff(times) == pytest.approx(1 / shown, abs=1e-6)


def test_the_stretches_that_were_asked_for_come_first_and_the_rest_is_filled(tmp_path):
    def draw(i, picture):
        square(range(60, 72))(i, picture)
        picture[30:34, :] = 60 + 2 * (i // 5)  # something slow goes on all the time

    path = written(tmp_path / "film.mp4", video(150, draw))
    seconds = [at for at, _ in film.close(path, room=16)]
    assert {round(at / 30, 2) for at in range(60, 72)} <= set(seconds) and len(seconds) <= 16
    asked = [at for at, _ in film.close(path, asked=[[4.0, 4.9]], room=16)]
    assert any(4.0 <= at <= 4.9 for at in asked) and any(1.9 <= at <= 2.5 for at in asked) and len(asked) <= 16
    both = [at for at, _ in film.close(path, asked=[[2.0, 2.3], [4.0, 4.9]], room=8)]
    assert any(at <= 2.3 for at in both) and any(at >= 4 for at in both) and len(both) <= 8


def test_what_happens_outside_of_the_busiest_stretch_is_shown_too(tmp_path):
    def draw(i, picture):
        square(range(20, 40))(i, picture)
        if 80 <= i < 110:  # something small that goes on for longer
            picture[4:10, 2 * (i - 80) : 2 * (i - 80) + 6] = 120

    path = written(tmp_path / "film.mp4", video(150, draw))
    busiest = [at for at, _ in film.close(path, room=16)]
    assert not any(at > 2.6 for at in busiest)
    more = [at for at, _ in film.close(path, room=16, rest=8)]
    assert set(busiest) < set(more) and more == sorted(more) and len(more) <= 24
    late = [at for at in more if 2.6 < at < 3.7]
    assert len(late) >= 4 and max(b - a for a, b in zip(late, late[1:])) < 0.4, "spread over all of it"


def test_only_the_part_that_shows_the_effect_says_where_most_changes(tmp_path):
    def draw(i, picture):
        if 20 <= i < 30:
            picture[:, 32:] = 30 + 20 * (i - 20)
        if 100 <= i < 110:
            picture[4:14, 2 * (i - 100) : 2 * (i - 100) + 8] = 230

    path = written(tmp_path / "film.mp4", video(150, draw))
    left = [at for at, _ in film.close(path, part=[0, 0, 0.45, 1], room=8)]
    right = [at for at, _ in film.close(path, part=[0.55, 0, 1, 1], room=8)]
    assert left and all(3.2 <= at <= 3.7 for at in left) and right and all(0.6 <= at <= 1.1 for at in right)


def test_a_file_that_is_no_video_is_refused(tmp_path):
    (tmp_path / "film.mp4").write_bytes(b"nothing")
    with pytest.raises(Problem) as err:
        list(film.frames(tmp_path / "film.mp4"))
    assert err.value.code == "MEDIA_REFERENCE"


def test_the_picture_at_a_second_is_the_nearest_one_and_there_is_none_after_the_end(tmp_path):
    path = written(tmp_path / "steps.mp4", video(30, lambda i, picture: picture.fill(6 * i)))
    level = lambda seconds: round(float(np.asarray(film.at(path, seconds)).mean()) / 6)
    assert [level(second) for second in (0, 0.33, 0.34, 0.37, 0.97)] == [0, 10, 10, 11, 29]
    assert film.at(path, 5) is None and film.at(path, 0, (0, 0, 0.5, 1)).size == (32, 36)
