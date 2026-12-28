"""How a film changes and moves, from all its pictures: when something begins, is strongest and ends, how much of the picture it covers, and
which parts of the picture move where to and how fast. Movement of the whole picture is the camera's and is told as that. Nothing here knows
what the film shows. Times are seconds, places and lengths widths of the picture from its middle, to the right and upwards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from . import compare
from .measure import LUMA, hex_of

WIDE = 240  # pixels across, for following movement
LEAST = 120  # and for what stands out
STANDS = (8, 24)  # of 255: what differs by more from the place without the effect stands out from it. The first in a film that hardly changes
CLEAR = 0.3  # of what differs most: so much stands out, between those two
SAMPLES = 64  # pictures from which the place without the effect is worked out
SAME = 0.4  # of 255 on average: a picture that was only shown again, as films with fewer pictures a second do
SHOWN_AGAIN = 3  # times at most that such a picture is taken for one
EDGES = 20  # steepness in 255 a pixel needs so that its movement can be seen
WHOLE = 0.6  # share of what moves that has to move alike to be the camera
PIXEL = 0.12  # widths a second: slower than a pixel from one picture to the next. The camera is only believed when it goes on
GOES_ON = 9  # over so many pictures
SLOW = 0.03  # widths a second: a slower camera stands still
WINDOWS = 64  # stretches of the film for which movement is told, at most
TOGETHER = 3  # pictures of such a stretch at least
RISES = 0.12  # of the range of a film: what grows by less, or by less than FAINT, is no change
FAINT = 0.0002
FAST = 0.12  # widths a second: from there on a movement counts
FOLLOWED = 0.02  # share of a place that has to show where it moves to


@dataclass
class Track:
    seconds: np.ndarray  # [picture]
    covers: np.ndarray  # share of the picture that stands out
    strength: np.ndarray  # how much it stands out, over the whole picture, from 0 to 1
    brightness: np.ndarray  # of what stands out
    colour: np.ndarray  # [picture, 3], of what stands out
    centre: np.ndarray  # [picture, (across, up)] of what stands out
    camera: np.ndarray  # [picture, (across, up)]: how fast the whole picture moves
    speed: np.ndarray  # [picture, row, column, (across, up)] without the camera
    seen: np.ndarray  # [picture, row, column]: how much of the cell shows where it moves to
    tall: float  # height of the picture in widths of it


def _resized(picture: np.ndarray, wide: int) -> np.ndarray:
    import cv2

    return cv2.resize(picture, (wide, max(1, round(wide * picture.shape[0] / picture.shape[1]))), interpolation=cv2.INTER_AREA)


def _flow(dis, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where every pixel of the grey picture `a` has gone in `b`, and how far that can be trusted: it has to lead back, to stand on an edge and
    to explain why the pictures differ."""
    import cv2

    there, back = dis.calc(a, b, None), dis.calc(b, a, None)
    high, wide = a.shape
    y, x = np.mgrid[:high, :wide].astype(np.float32)
    at = x + there[..., 0], y + there[..., 1]
    inside = (at[0] >= 0) & (at[0] <= wide - 1) & (at[1] >= 0) & (at[1] <= high - 1)
    came = cv2.remap(back, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    moved = cv2.remap(b, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    grey = a.astype(np.float32)
    before, after = (cv2.GaussianBlur(np.abs(other - grey), (0, 0), 4) for other in (b.astype(np.float32), moved))
    steep = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    good = inside & (np.hypot(*(there + came).transpose(2, 0, 1)) < 1 + 0.1 * np.hypot(*there.transpose(2, 0, 1))) & (steep > EDGES)
    # Where nothing changed, standing still explains it.
    return there, good * np.where(before < 2, 1.0, np.clip(1 - after / np.maximum(before, 2), 0, 1))


def _alike(speed: np.ndarray, trust: np.ndarray, cell, population) -> np.ndarray:
    """Camera motion needs agreement across the image. An island of texture on a plain ground can
    supply most of the trackable pixels without saying anything about the rest of the picture."""
    reliable = trust > 0.3
    chosen = speed[reliable]
    if len(chosen) < FOLLOWED * trust.size:
        return np.zeros(2)
    middle = np.median(chosen, 0)
    near = np.hypot(*(chosen - middle).T) < 0.03 + 0.25 * np.hypot(*middle)
    support = np.bincount(cell[reliable.ravel()][near], minlength=len(population))
    spread = (support >= FOLLOWED * population).mean()
    return middle if near.mean() >= WHOLE and spread >= WHOLE else np.zeros(2)


def _ground(pictures: list[np.ndarray], valid=None) -> np.ndarray:
    """The place without the effect, as far as the film shows it: what its calmer half has in common."""
    indices = np.rint(np.linspace(0, len(pictures) - 1, min(len(pictures), SAMPLES))).astype(int)
    some = np.stack([pictures[i] for i in indices]).astype(float)
    if valid is not None:
        # A pan uncovers places that were outside another frame. Repeating the border there
        # would manufacture both a background and a change that the film never showed.
        mask = np.stack([valid[i] for i in indices])
        some = np.ma.array(some, mask=np.broadcast_to(~mask[..., None], some.shape))
    calm = np.argsort(some.reshape(len(some), -1, 3).std(1).sum(1), kind="stable")
    quiet = some[calm[: (len(some) + 1) // 2]]
    return np.median(quiet, 0) if valid is None else np.ma.median(quiet, 0).filled(np.nan)


def follow(film: Iterable[tuple[float, np.ndarray]], place: np.ndarray | None = None) -> Track:
    """`film` gives its pictures one after another as (seconds, RGB), `place` is one without the effect, if there is any."""
    import cv2

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    seconds, small, camera, speed, seen, span = [], [], [], [], [], []
    before, since, grid = None, 0.0, None
    for at, picture in film:
        picture = _resized(picture, WIDE)
        grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
        if grid is None:
            grid = compare.grid((grey.shape[1], grey.shape[0]))
            rows, columns = (np.minimum(np.arange(n) * cells // n, cells - 1) for n, cells in zip(grey.shape, grid))
            cell = (rows[:, None] * grid[1] + columns[None]).ravel()
            population = np.bincount(cell, minlength=grid[0] * grid[1])
        velocity, count, whole = np.zeros((*grid, 2)), np.zeros(grid), np.zeros(2)
        again = before is not None and cv2.absdiff(grey, before).mean() < SAME
        if before is not None and not again:
            there, trust = _flow(dis, before, grey)
            pace = there * (1, -1) / WIDE / max(at - since, 1e-3)
            whole = _alike(pace, trust, cell, population)
            weight = trust.ravel()
            total = np.bincount(cell, weight, grid[0] * grid[1])
            for axis in (0, 1):
                velocity[..., axis] = (np.bincount(cell, weight * pace[..., axis].ravel(), len(total)) / np.maximum(total, 1e-6)).reshape(grid)
            count = (total / np.maximum(population, 1)).reshape(grid)
        span.append((at - since) / (at - seconds[-1]) if seconds and at > seconds[-1] else 1.0)
        if not again:
            before, since = grey, at
        elif seconds and at - since > SHOWN_AGAIN / 30:
            since = seconds[-1]  # it stands still
        seconds.append(at)
        small.append(_resized(picture, LEAST))
        camera.append(whole)
        speed.append(velocity)
        seen.append(count)
    # Local speeds cover the time since the last distinct picture. Camera displacement is integrated
    # over consecutive timestamps, so it must include the elapsed time of any repeated pictures.
    camera, speed, seen = np.array(camera), np.array(speed), np.array(seen)
    steps = _steady(camera * np.asarray(span)[:, None])
    local = speed - np.where(steps != 0, camera, 0)[:, None, None]
    return _track(np.array(seconds), small, steps, np.where((seen > 0)[..., None], local, 0), seen,
                  None if place is None else _resized(place, LEAST))


def _steady(camera: np.ndarray) -> np.ndarray:
    """A camera without the trembling of a film whose pictures are not quite alike."""
    goes = np.stack([np.convolve(np.pad(axis, GOES_ON // 2, "edge"), np.ones(GOES_ON) / GOES_ON, "valid") for axis in camera.T], 1)
    return np.where(((np.hypot(*camera.T) > PIXEL) | (np.hypot(*goes.T) > SLOW))[:, None], camera, 0)


def _track(seconds, small, camera, speed, seen, place=None) -> Track:
    import cv2

    # Held against the first picture, wherever the camera has gone since.
    steps = np.diff(seconds, prepend=seconds[0])[:, None] * camera
    gone = np.cumsum(steps, 0) * LEAST * (1, -1)
    high, wide = small[0].shape[:2]
    still, valid = small, None
    if camera.any():
        still, valid = [], []
        for picture, (x, y) in zip(small, gone):
            still.append(cv2.warpAffine(picture, np.float32([[1, 0, -x], [0, 1, -y]]), (wide, high)))
            xx, yy = np.arange(wide) + x, np.arange(high) + y
            valid.append(((yy >= 0) & (yy <= high - 1))[:, None] & (xx >= 0) & (xx <= wide - 1))
    ground = _ground(still, valid) if place is None or valid is not None else place.astype(float)
    across, up = (np.arange(wide) + 0.5) / wide - 0.5, (high / 2 - np.arange(high) - 0.5) / wide
    differs = [np.abs(picture - ground).max(-1) for picture in still]
    if valid is not None:
        differs = [np.where(inside & np.isfinite(away), away, 0.0) for inside, away in zip(valid, differs)]
    stands = min(STANDS[1], max(STANDS[0], CLEAR * float(np.percentile(differs, 99.9))))
    rows = []
    for picture, away in zip(still, differs):
        out = away > stands
        weight = np.where(out, away, 0)
        total = max(float(weight.sum()), 1e-6)
        colour = picture[out].mean(0) if out.any() else np.zeros(3)
        rows.append((out.mean(), weight.mean() / 255, colour @ LUMA / 255, *colour, weight.sum(0) @ across / total, weight.sum(1) @ up / total))
    rows = np.array(rows)
    return Track(seconds, rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3:6], rows[:, 6:8], camera, speed, seen, high / wide)


def _turns(curve: np.ndarray, least: float) -> list[int]:
    """Where a curve turns, low and high by turns and beginning low, leaving out what goes up or down by less than `least`."""
    turns, low, high, rising = [], 0, 0, True
    for at, value in enumerate(curve):
        if rising:
            if value > curve[high]:
                high = at
            if not turns and curve[high] - curve[low] < least and value < curve[low]:
                low = high = at
            if value <= curve[high] - least and curve[high] - curve[low] >= least:
                turns += [low, high]
                low, rising = at, False
        else:
            if value < curve[low]:
                low = at
            if value >= curve[low] + least:
                high, rising = at, True
    if rising and curve[high] - curve[low] >= least:
        turns += [low, high]
        low = high + int(np.argmin(curve[high:]))
    return [*turns, low]


def changes(track: Track) -> list[dict]:
    """What grows and fades in a film, one after another."""
    curve, at = track.strength, track.seconds
    least = max(FAINT, RISES * float(np.ptp(curve)))
    # What is there from the first picture on has grown before it.
    turns = _turns(np.concatenate([[0.0], curve]), least)
    out = []
    for low, high, after in zip(turns[::2], turns[1::2], turns[2::2]):
        low, high, after = max(0, low - 1), high - 1, max(0, after - 1)
        up, down = curve[high] - curve[low], curve[high] - curve[after]
        begin = low + int(np.argmax(curve[low : high + 1] > curve[low] + 0.1 * up)) if up > least else low
        top = begin + int(np.argmax(curve[begin : high + 1] >= curve[high] - 0.05 * max(up, down)))
        end = high + int(np.argmax(curve[high : after + 1] < curve[after] + 0.1 * down)) if down >= least else len(curve) - 1
        look = lambda i: {"covers": round(float(track.covers[i]), 3), "brightness": round(float(track.brightness[i]), 2), "colour": hex_of(track.colour[i]),
                          "centre": [round(float(v), 2) for v in track.centre[i]]}
        out.append({"begins": round(float(at[begin]), 2), "strongest": round(float(at[top]), 2), "ends": round(float(at[end]), 2), "from": look(low), "to": look(top)})
    return out


def _stretches(track: Track, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How fast every cell moves in each stretch of the film, as [stretch, row, column, (across, up)], and where that can be seen."""
    which = np.searchsorted(edges, track.seconds, "right") - 1
    speed, seen = np.zeros((len(edges) - 1, *track.speed.shape[1:])), np.zeros((len(edges) - 1, *track.seen.shape[1:]))
    for stretch in range(len(edges) - 1):
        inside = which == stretch
        if inside.any():
            weight = track.seen[inside]
            total = weight.sum(0)
            speed[stretch] = (track.speed[inside] * weight[..., None]).sum(0) / np.maximum(total, 1e-6)[..., None]
            seen[stretch] = total / inside.sum()
    return speed, seen


def moves(reference: Track, current: Track | None = None, *, most: int) -> list[dict]:
    """The largest movements of a film or, held against the film `current`, the parts that move most differently, the largest first."""
    lasts = float(reference.seconds[-1]) + 1e-3
    edges = np.linspace(0, lasts, max(2, min(WINDOWS + 1, 1 + len(reference.seconds) // TOGETHER)))
    speed, seen = _stretches(reference, edges)
    films = [("reference", speed)]
    value, known = speed, seen >= FOLLOWED
    if current is not None:
        other, also = _stretches(current, edges)
        films.append(("current", other))
        value, known = other - speed, known & (also >= FOLLOWED)
    value, tall = np.where(known[..., None], value, 0), reference.tall
    found = []
    for axis in (0, 1):
        for sign in (1, -1):
            over = sign * value[..., axis] - FAST
            for _ in range(most):
                weight, box = compare.largest(over)
                if box is None:
                    break
                found.append((weight, box))
                over[box] = np.minimum(over[box], -FAST)
    out, boxes = [], []
    for _, box in sorted(found, key=lambda one: -one[0]):
        if len(out) == most:
            break
        if any(compare.shared(box, other) >= compare.ALIKE for other in boxes):
            continue
        boxes.append(box)
        when, inside = box[0], known[box]
        across, up = compare.place(box, seen.shape[1:], tall)
        rows = {name: {"moves": [round(float(v), 2) for v in film[box][inside].mean(0)]} for name, film in films}
        out.append({"seconds": [round(float(edges[when.start]), 2), round(float(edges[when.stop]), 2)], "across": across, "up": up,
                    **(rows if current is not None else rows["reference"])})
    return out


def camera(track: Track) -> list[dict]:
    """When the camera of a film moves: how far it has gone at the end, and the way it went, which is longer when it shakes."""
    out, steps = [], np.diff(track.seconds, prepend=track.seconds[0])[:, None] * track.camera
    on = np.flatnonzero(track.camera.any(1))
    for run in np.split(on, np.flatnonzero(np.diff(on) > GOES_ON) + 1) if len(on) else []:
        gone, way = steps[run].sum(0), float(np.hypot(*steps[run].T).sum())
        if way > SLOW:
            out.append({"seconds": [round(float(track.seconds[max(0, run[0] - 1)]), 2), round(float(track.seconds[run[-1]]), 2)],
                        "goes": [round(float(v), 2) for v in gone], "way": round(way, 2)})
    return out
