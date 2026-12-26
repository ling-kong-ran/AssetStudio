"""Where and when two films of the same length differ, and by how much. The pictures are cut into cells; a cell knows how bright it is, its
colour, and how dark and how bright its darkest and brightest parts are. Neighbouring cells that differ in the same way, at one moment or at
several one after another, are one difference. What differs most of the time in the same way, as the place does that a film was taken in, is
one that counts once and not again at every moment. Nothing here knows what the pictures show."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .measure import LUMA, hex_of

ACROSS = 12  # cells along the longer side of a picture
FINE = 16  # pixels of a cell
PARTS = 8  # of a cell to a side in which its light is kept
EDGE = 2  # of these pixels at every side of a picture are not looked at: videos are often black or smeared there
ENDS = 5  # percent of a cell that are darker than its `dark`, and brighter than its `bright`
# From which difference on a cell counts, of 1. Two films of something that lives never agree in less.
COUNTS = {"brightness": 0.12, "contrast": 0.25, "colour": 0.08}
LOUD = {"brightness": 0.5, "contrast": 0.75}  # how much a cell changes in a film for which that holds. In one that changes by less, less counts,
QUIET = 1 / 12  # down to this share: what is still smaller is noise
WORDS = {("brightness", 1): "brighter", ("brightness", -1): "darker", ("contrast", 1): "more contrast", ("contrast", -1): "less contrast",
         ("colour", 1): "other colour"}
ALIKE = 0.5  # two differences that share so much of their boxes are told as one
WINDOWS = (2, 4, 8)  # cells to a side that are looked at together for the distance between two films
LEVELS = 8  # parts of a window, from its darkest to its brightest one
STEP = 0.1  # seconds within which something changes, for that distance
GREY = 0.42  # of the difference picture, where both agree
# Its colours: too bright is lighter than that grey and too dark is darker, so that both can be told apart by eyes that see fewer colours,
# and in a picture without any. Another colour is as light as the grey.
PAINT = {"brighter": (1.0, 0.7, 0.1), "darker": (0.0, 0.1, 0.8), "other colour": (0.85, 0.25, 0.75)}
SMALL = 0.02  # of the largest one of its kind: what is smaller is not worth finding


@dataclass
class Cells:
    """A picture as cells, each value as [row, column], brightness from 0 to 1."""

    mean: np.ndarray
    dark: np.ndarray
    bright: np.ndarray
    colour: np.ndarray  # [row, column, 3]
    tall: float  # height of the picture in widths of it
    fine: np.ndarray  # how bright it is in parts of a cell, `PARTS` to a side


@dataclass
class Difference:
    what: list[str]
    box: tuple[slice, slice, slice]  # of [moment, row, column]
    weight: float  # by how much it goes beyond what counts, over all its cells and moments
    moment: int  # the one of its moments at which it is largest


def grid(size) -> tuple[int, int]:
    """Rows and columns of a picture that is so wide and so high."""
    return tuple(max(1, round(ACROSS * side / max(size))) for side in (size[1], size[0]))


def cells(image: Image.Image) -> Cells:
    rows, columns = grid(image.size)
    small = np.asarray(image.convert("RGB").resize((columns * FINE, rows * FINE), Image.Resampling.BOX), float) / 255
    small = np.pad(small[EDGE:-EDGE, EDGE:-EDGE], ((EDGE, EDGE), (EDGE, EDGE), (0, 0)), "edge")
    parts = small.reshape(rows, FINE, columns, FINE, 3).transpose(0, 2, 1, 3, 4).reshape(rows, columns, -1, 3)
    luma = parts @ LUMA
    dark, bright = np.percentile(luma, (ENDS, 100 - ENDS), axis=2)
    size = FINE // PARTS
    fine = (small @ LUMA).reshape(rows * PARTS, size, columns * PARTS, size).mean((1, 3))
    return Cells(luma.mean(2), dark, bright, parts.mean(2), image.height / image.width, fine)


def _tint(colour, mean):
    return colour / np.maximum(mean, 0.02)[..., None]


def _nearer(seen: np.ndarray, added: np.ndarray, colours: bool = False) -> np.ndarray:
    """A difference in what is `seen`, or in what each film has `added` to its own place, whichever is smaller, and none where the two
    point to opposite sides. What covers its place looks alike on every place, light does not: only what differs both ways differs."""
    size, along = np.abs, seen * added
    if colours:
        size, along = lambda value: np.sqrt((value ** 2).sum(-1, keepdims=True)), along.sum(-1, keepdims=True)
    return np.where(along <= 0, 0.0, np.where(size(seen) <= size(added), seen, added))


def _apart(reference: Cells, current: Cells, places: tuple[Cells | None, Cells | None] = (None, None)) -> dict[str, np.ndarray]:
    """How far the current picture is from the reference in every cell, the sign saying in which direction. Colours, [row, column, 3], are
    compared as if both were as bright as the darker one. `places`: that of the reference and that of the current film with nothing in them;
    when both are known, how those two differ is no difference."""
    dimmer = np.minimum(reference.mean, current.mean)[..., None]

    def between(one: Cells, other: Cells) -> dict[str, np.ndarray]:
        return {"brightness": other.mean - one.mean, "contrast": (other.bright - other.dark) - (one.bright - one.dark),
                "colour": dimmer * (_tint(other.colour, other.mean) - _tint(one.colour, one.mean))}

    seen = between(reference, current)
    if None in places:
        return seen
    place = between(*places)
    return {kind: _nearer(value, value - place[kind], kind == "colour") for kind, value in seen.items()}


def brighter(reference: Cells, current: Cells, places: tuple[Cells | None, Cells | None]) -> np.ndarray:
    """By how much every cell of the current picture is brighter than in the reference, below 0 darker. `places` as in `_apart`."""
    return _apart(reference, current, places)["brightness"]


def lasts(seconds) -> np.ndarray:
    """How long every moment stands for the film: halfway to its neighbours."""
    if len(seconds) < 2:
        return np.ones(len(seconds))
    middle = np.convolve(seconds, (0.5, 0.5), "valid")
    return np.diff([2 * seconds[0] - middle[0], *middle, 2 * seconds[-1] - middle[-1]])


def usual(value: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """What of `value`, [moment, ...], is there for more than half of the time, with its sign."""
    order = np.argsort(value, 0)
    ranked, share = np.take_along_axis(value, order, 0), np.cumsum(weights[order], 0) / weights.sum()
    low = np.take_along_axis(ranked, np.argmax(share >= 0.5 - 1e-6, 0)[None], 0)[0]
    high = np.take_along_axis(ranked, np.argmax(share > 0.5 + 1e-6, 0)[None], 0)[0]
    return np.where(low > 0, low, np.where(high < 0, high, 0.0))


def _split(value: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A difference as what is there most of the time, and what is left at every moment. Where something covers the place the difference may
    be gone; then nothing is left."""
    always = usual(value, weights)
    left = value - always
    if value.ndim == 4:
        whole, less = (np.sqrt((v ** 2).mean(-1)) for v in (value, left))
        return np.sqrt((always ** 2).mean(-1)), np.minimum(whole, less)
    return always, np.where(np.abs(left) < np.abs(value), left, value)


def largest(value: np.ndarray):
    """The box of [moment, row, column] with the largest sum, and that sum. Every box is tried."""
    _, rows, columns = value.shape
    (top, foot), (left, right) = np.triu_indices(rows + 1, 1), np.triu_indices(columns + 1, 1)
    until = np.pad(value.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    until = until[:, foot] - until[:, top]
    until = np.pad((until[..., right] - until[..., left]).reshape(len(value), -1).cumsum(0), ((1, 0), (0, 0)))
    boxes = until[1:] - np.minimum.accumulate(until[:-1], 0)
    end, at = divmod(int(np.argmax(boxes)), boxes.shape[1])
    if boxes[end, at] <= 1e-9:
        return 0.0, None
    begin = int(np.argmin(until[: end + 1, at]))
    y, x = divmod(at, len(left))
    return float(boxes[end, at]), (slice(begin, end + 1), slice(int(top[y]), int(foot[y])), slice(int(left[x]), int(right[x])))


def shared(a, b) -> float:
    """What two boxes have in common, as a share of both together."""
    size = lambda box: np.prod([s.stop - s.start for s in box])
    common = np.prod([max(0, min(p.stop, q.stop) - max(p.start, q.start)) for p, q in zip(a, b)])
    return float(common / (size(a) + size(b) - common))


def loudness(films: list[list[Cells]], seconds: list[float], places: tuple[Cells | None, ...] = (None, None)) -> dict[str, float]:
    """How strongly the films change, against ones in which `COUNTS` holds: from QUIET to 1. Colours show as much as the brightness does.
    What stands on one of the `places` all the time is known by that place; without one only what comes and goes says how strong it is."""
    weights = lasts(seconds)

    def loud(kind, value):
        most = 0.0
        for film, place in zip(films, places):
            values = np.stack([value(one) for one in film])
            most = max(most, float(np.abs(values - (usual(values, weights) if place is None else value(place))).max()))
        return min(1.0, max(QUIET, most / LOUD[kind])) if most > 1 / 255 else 1.0  # films in which nothing changes do not say it

    bright = loud("brightness", lambda one: one.mean)
    return {"brightness": bright, "contrast": loud("contrast", lambda one: one.bright - one.dark), "colour": bright}


def differences(reference: list[Cells], current: list[Cells], seconds: list[float], places: tuple[Cells | None, Cells | None] = (None, None)) -> list[Difference]:
    """Every difference between two films, the largest first. `reference` and `current` are the same moments, `seconds` when they are.
    `places`: that of the reference and that of the current film with nothing in them, None where nobody knows it."""
    apart, weights = [_apart(a, b, places) for a, b in zip(reference, current)], lasts(seconds)
    loud = loudness([reference, current], seconds, places)
    counts = {kind: loud[kind] * least for kind, least in COUNTS.items()}
    found: list[Difference] = []
    for kind, sign in WORDS:
        whole = np.stack([one[kind] for one in apart])
        always, left = _split(whole, weights)
        whole = np.sqrt((whole ** 2).mean(-1)) if whole.ndim == 4 else sign * whole
        for over, lasting in ((sign * left - counts[kind], False), (sign * always[None] - counts[kind], True)):
            most = 0.0
            while True:
                weight, box = largest(over)
                if box is None or weight < SMALL * most:
                    break
                most = max(most, weight)
                rows = whole[box if not lasting else (slice(None), *box[1:])].sum((1, 2))
                begin = 0 if lasting else box[0].start
                found.append(Difference([WORDS[kind, sign]], (slice(0, len(whole)), *box[1:]) if lasting else box, weight, begin + int(np.argmax(rows))))
                over[box] = np.minimum(over[box], -counts[kind])
    out: list[Difference] = []
    for one in sorted(found, key=lambda one: -one.weight):
        same = next((d for d in out if shared(d.box, one.box) >= ALIKE), None)
        if same:
            same.what += [w for w in one.what if w not in same.what]
        else:
            out.append(one)
    for one in out:
        one.what.sort(key=list(WORDS.values()).index)
    return out


def place(box, cells: tuple[int, int], tall: float) -> tuple[list[float], list[float]]:
    """Where a box of [moment, row, column] lies, from the middle of the picture in widths of it: across and up."""
    _, rows, columns = box
    return ([round(x / cells[1] - 0.5, 2) for x in (columns.start, columns.stop)],
            [round((0.5 - y / cells[0]) * tall, 2) for y in (rows.stop, rows.start)])


def _side(films: list[Cells], box) -> dict:
    """What one film has in a box."""
    when, where = box[0], box[1:]
    inside = films[when]
    return {"brightness": round(float(np.mean([c.mean[where] for c in inside])), 2),
            "darkest": round(float(np.mean([c.dark[where] for c in inside])), 2), "brightest": round(float(np.mean([c.bright[where] for c in inside])), 2),
            "colour": hex_of(255 * np.mean([c.colour[where].mean((0, 1)) for c in inside], 0))}


def told(one: Difference, seconds: list[float], reference: list[Cells], current: list[Cells]) -> dict:
    """A difference in numbers a model can read: places from the middle of the picture in widths of it, as in `measure.picture`."""
    when, (across, up) = one.box[0], place(one.box, reference[0].mean.shape, reference[0].tall)
    return {"what": one.what, "seconds": [seconds[when.start], seconds[when.stop - 1]], "across": across, "up": up,
            "reference": _side(reference, one.box), "current": _side(current, one.box)}


def _windows(value: np.ndarray, by: int) -> np.ndarray:
    """`value`, [moment, row, column, ...], in windows of `by` times `by`, each reaching halfway into the next, as [moment, window, one of
    theirs, ...]. A picture that is smaller than a window is one."""
    for axis in (1, 3):  # the columns come after the windows that lie below each other and their rows
        long = value.shape[axis]
        size = min(by, long)
        starts = sorted({*range(0, long - size + 1, max(1, size // 2)), long - size})
        value = np.stack([value.take(range(at, at + size), axis) for at in starts], axis)
    value = np.moveaxis(value, 3, 2)  # [moment, down, across, row, column, ...]
    return value.reshape(len(value), value.shape[1] * value.shape[2], -1, *value.shape[5:])


def _levels(fine: np.ndarray, by: int) -> np.ndarray:
    """How bright the windows are from their darkest to their brightest part, [moment, window, level]. Where in a window something is makes
    no difference, only how much there is of it and how bright."""
    ranked = np.sort(_windows(fine, by * PARTS), -1)
    return ranked.reshape(*ranked.shape[:2], LEVELS, -1).mean(-1)


def _sizes(value: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """What every moment has of the whole. Within a picture a large difference at one place counts for more than a small one everywhere; quiet
    moments count beside loud ones."""
    return np.sqrt((value.reshape(len(value), -1) ** 2).mean(1)) * weights / weights.sum()


def distances(reference: list[Cells], current: list[Cells], empty: Cells, seconds: list[float], quiet: Cells | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """How far two films are apart in brightness and colour and in how the brightness changes from one moment to the next, each with how far
    both together are from an empty one, which nothing goes beyond. Measured in what counts, and for every moment what it has of the sum.
    `empty`: the place of the current film with nothing in it; `quiet`: that of the reference. While nobody knows it the two are taken for the same.

    Films are compared in windows of several sizes, and in a window by how much of it is how bright, not by where: something of the right
    kind that is a little off or a little too large is nearer than something that is missing. What moves is seen in windows of half the
    size: in larger ones it looks as if it stood still."""
    weights, at, films, places = lasts(seconds), np.asarray(seconds), (reference, current), ([quiet or empty], [empty])
    after = np.searchsorted(at, at + STEP - 1e-6)
    before = np.flatnonzero(after < len(at))
    out = {kind: (np.zeros(len(at)), np.zeros(len(at))) for kind in ("brightness", "colour", "change")}

    def add(kind, apart, both, weights=weights, to=np.arange(len(at))):
        counts = COUNTS["colour" if kind == "colour" else "brightness"] * len(WINDOWS)
        far, most = out[kind]
        np.add.at(far, to, _sizes(apart, weights) / counts)
        np.add.at(most, to, sum(_sizes(one, weights) for one in both) / counts)

    for by in WINDOWS:
        light, still = ([_levels(np.stack([one.fine for one in cells]), by) for cells in both] for both in (films, places))
        apart = light[1] - light[0]
        add("brightness", _nearer(apart, apart - (still[1] - still[0])), [value - place for value, place in zip(light, still)])
        # Colours count as much as the darker of the two shows them.
        mean = [value.mean(-1) for value in light]
        dimmer = np.minimum(*mean)[..., None]
        tints, own = ([_tint(_windows(np.stack([one.colour for one in cells]), by).mean(2), value.mean(-1)) for cells, value in zip(both, bright)]
                      for both, bright in ((films, light), (places, still)))
        apart = dimmer * (tints[1] - tints[0])
        add("colour", _nearer(apart, apart - dimmer * (own[1] - own[0]), True), [dimmer * (value - place) for value, place in zip(tints, own)])
        if len(before):
            seen = [_windows(np.stack([one.mean for one in cells]), by // 2).mean(-1) for cells in films]
            change = [value[after[before]] - value[before] for value in seen]
            add("change", change[1] - change[0], change, weights[before], after[before])  # the moment that it leads to has it
    return out


def picture(reference: Image.Image, current: Image.Image, boxes: list[tuple[str, tuple[slice, slice, slice]]] = (), loud: float = 1.0,
            places: tuple[Image.Image, Image.Image] | None = None) -> Image.Image:
    """Grey where both agree or differ by less than counts, PAINT where they do not, as strongly as it counts in films of that `loudness`.
    `boxes`: the mark and the box of every difference to outline. `places` as in `_apart`."""
    size = reference.size
    soft = ImageFilter.GaussianBlur(max(size) / 100)
    looks = [np.asarray(side.convert("RGB").resize(size, Image.Resampling.BILINEAR).filter(soft), float) / 255 for side in (reference, current, *(places or ()))]
    bright = [look @ LUMA for look in looks]
    tints = [_tint(look, luma) for look, luma in zip(looks, bright)]
    light, tint = bright[1] - bright[0], tints[1] - tints[0]
    if places:
        light, tint = _nearer(light, light - (bright[3] - bright[2])), _nearer(tint, tint - (tints[3] - tints[2]), True)
    shows = lambda value, least, most: np.clip((value / loud - least) / (most - least), 0, 1)
    strong = shows(np.abs(light), COUNTS["brightness"], 0.5)
    other = shows(np.minimum(*bright[:2]) * np.sqrt((tint ** 2).mean(-1)), COUNTS["colour"], 0.25) * (1 - strong)
    out = np.full((*strong.shape, 3), GREY)
    for much, name in ((strong * (light > 0), "brighter"), (strong * (light < 0), "darker"), (other, "other colour")):
        out += much[..., None] * (np.array(PAINT[name]) - GREY)
    image = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    draw, font, (rows, columns) = ImageDraw.Draw(image), ImageFont.load_default(size=20), grid(size)
    for i, (mark, (_, high, wide)) in enumerate(boxes):
        left, top, right, foot = wide.start * size[0] / columns, high.start * size[1] / rows, wide.stop * size[0] / columns, high.stop * size[1] / rows
        draw.rectangle((left, top, right - 1, foot - 1), outline=(0, 0, 0), width=4)
        draw.rectangle((left + 1, top + 1, right - 2, foot - 2), outline=(255, 255, 255), width=2)
        # Boxes may begin at the same corner; their marks stand next to each other then.
        draw.text((left + 7 + 20 * sum((b[1].start, b[2].start) == (high.start, wide.start) for _, b in boxes[:i]), top + 4), mark, fill=(255, 255, 255),
                  font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return image


def still(reference, current, mask, limits):
    """Unregistered, normalized errors. No centroid exists on a frame with zero light."""
    rgb, now = [np.asarray(im.convert("RGB"), dtype=float) / 255 for im in (reference, current)]
    weight = np.asarray(reference.getchannel("A"), float) / 255 if mask == "alpha" else np.ones(rgb.shape[:2])
    if not weight.any():
        return {}, None
    weight /= weight.sum()
    a, b = [side @ LUMA for side in (rgb, now)]
    errors = {}
    if "brightness" in limits:
        errors["brightness"] = float((weight * abs(a - b)).sum())
    if "colour" in limits:
        errors["colour"] = float((weight * abs(rgb - now).mean(-1)).sum())
    displacement = None
    if "shape" in limits or "position" in limits:
        a, b = a * weight, b * weight
        if a.any() and b.any():
            delta = b / b.sum() - a / a.sum()
            if "shape" in limits:
                errors["shape"] = float(np.abs(delta).sum() / 2)
            if "position" in limits:
                displacement = [float(delta.sum(axis) @ np.arange(side)) for axis, side in enumerate(reference.size)]
                errors["position"] = float(np.linalg.norm(displacement) / np.linalg.norm(reference.size))
    return errors, displacement
