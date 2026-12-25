"""An effect held against the film it is made after: filmed the same way, picture by picture, where and when they differ, how they move, and
which layers are there where they differ most. Only measured: what a difference means and what to do about it is for whoever designs."""

from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image

from ..const import const, shown as shown_limit
from ..designing import Picture
from ..i18n import tr
from . import compare, film, measure, movement, stage
from .schema import FPS

WIDE = 400  # longer side of a picture that stands beside its reference
LARGE = 640  # of one that is shown with its differences
SMALL = 320  # and of one that shows or measures a single layer
SEEN = 6  # of 255: a smaller difference between two pictures is not visible
WHITE = 250  # of 255 in every channel: burnt out
CLOSE = 16  # moments of the busiest stretches, beside the telling ones
LARGEST = 8  # differences that are told, and marked in the pictures
SHOWN = 4  # moments that are shown large with their differences
DEEP = 3  # moments at which every single layer is looked at
PACE = 2  # pictures after which it is known how long one takes
MOVES = 6  # movements that are told
FOLLOWS = 0.1  # seconds from one picture to the next up to which a movement can be followed
LIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # how the stage is lit to find out which light is the one of the reference
ALONE = 0.3  # light of the stage on which a layer is shown alone: dark ones and bright ones both stand out from it


HELP = {  # what the numbers mean, by the name they have in the task
    "distance": (
        "`distance` says how far CURRENT is from the reference, 0 is the same and 100 has nothing in common; `parts` how much of it comes from what, "
        "`change` from how the brightness goes up and down from one moment to the next."),
    "differences": (
        "`differences` were counted on all pictures of both, the largest first: `what` CURRENT is, compared with the reference, from the first to the last of its `seconds`, "
        "in the part of the picture `across` and `up`. `darkest` and `brightest` are the ends of the brightness in that part. One that lasts from the first to the last "
        "moment may be the place the video was taken in: CURRENT stands on an empty stage that is lit about as brightly."),
    "layers": (
        "`layers` says for some of these moments what each layer of the current design does to the picture, as [all over it, inside the difference `mark`]: `covers` is the share it changes, "
        "`adds` the brightness it adds or, below 0, takes away, `burnsOut` the share that is burnt out to white only because of it. The `unseen` ones are there and change nothing."),
    "motion": (
        "`motion` was followed through all pictures. `changes`: what stands out from the place `begins` to grow, is `strongest` and `ends` to fade at these seconds; `from` and `to` are "
        "before it grows and when it is strongest, `covers` the share of the picture and `centre` its middle, across and up. `moves`: in this stretch and part of the picture things "
        "move so fast to the right and upwards, in widths of the picture a second, below 0 to the left and downwards, `reference` and `current` beside each other where both could be followed. `camera`: the camera of the video itself moves then and `goes` so far "
        "in all, on a `way` that is longer when it shakes; it is not in the other numbers."),
}
SHOWS = {
    "compare.png": "the telling moments, above REFERENCE, below CURRENT",
    "differences.png": "the moments that differ most. In DIFFERENCE red is where CURRENT is brighter, blue where it is darker, green where it has another colour, grey where both agree, against how strongly the films change at all; "
                       "the numbers are the `mark` of `differences`",
    "close.png": "moments close together, above REFERENCE, below CURRENT",
    "alone.png": "single layers of the current design at the moments of `layers`, each alone, on a stage with some light",
}


@dataclass
class Film:
    """A reference video and its telling moments as (seconds, picture)."""

    path: str
    moments: list[tuple[float, str]]


@dataclass
class Moment:
    seconds: float
    reference: Image.Image
    current: Image.Image
    telling: bool = True

    @property
    def frame(self) -> int:
        return round(self.seconds * FPS)


@dataclass
class Seen:
    """All pictures of a film: when each was taken, its cells, and how it moves."""

    seconds: list[float]
    cells: list[compare.Cells]
    track: movement.Track


@dataclass
class Held:
    """What came out for one film."""

    moments: list[Moment]
    told: list[dict[str, Any]] = field(default_factory=list)
    layers: list[dict[str, Any]] = field(default_factory=list)  # {"seconds", "mark", "layers", "unseen"}
    alone: list[Picture] = field(default_factory=list)
    shown: list[Picture] = field(default_factory=list)  # the moments that differ most, with where they do
    moved: dict[str, Any] | None = None  # `motion` of the two
    distance: dict[str, Any] | None = None  # `distance` of the two


def opened(png) -> Image.Image:
    with Image.open(io.BytesIO(png)) as im:
        return im.convert("RGB")


def encoded(image: Image.Image) -> bytes:
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def wanted(picture: Image.Image, view) -> Image.Image:
    """The part of a reference picture that shows the effect, all of it while nobody has said which."""
    left, top, right, bottom = view["part"] if view else (0, 0, 1, 1)
    return picture.crop((round(left * picture.width), round(top * picture.height), round(right * picture.width), round(bottom * picture.height)))


def as_filmed(view, reference: Image.Image, longer: int) -> tuple[tuple[int, int], dict]:
    """Size and camera of a shot that shows the effect as a reference picture was filmed."""
    aspect = reference.width / reference.height
    size = tuple(max(2, round(side * longer / max(aspect, 1))) for side in (aspect, 1))
    away = view["width"] / 2 / (math.tan(math.radians(stage.FOV / 2)) * aspect)
    down = math.radians(view["down"])
    return size, dict(eye=(0.0, view["aim"] + away * math.sin(down), max(0.01, away * math.cos(down))), target=(0.0, view["aim"], 0.0))


def there(header, frame) -> list[str]:
    """The layers that have something to draw at a preview frame, in the order they are drawn."""
    out, begin = [], 0
    for index, phase in enumerate(header["phases"]):
        lasts, at = phase["frames"] * phase["repeats"], frame - begin
        begin += lasts
        endless = index == len(header["phases"]) - 1 and phase["loop"]
        for draw in phase["draws"]:
            on = 0 <= at < lasts + (0 if endless else phase["tail"]) if phase["loop"] else draw["first"] <= at < draw["first"] + draw["frames"]
            if on and draw["type"] != "shake" and draw["layer"] not in out:
                out.append(draw["layer"])
    return out


def _within(shape, box) -> tuple[slice, slice]:
    """The pixels of a difference in a picture of this height and width."""
    high, wide = shape
    rows, columns = compare.grid((wide, high))
    return (slice(round(box[1].start * high / rows), round(box[1].stop * high / rows)),
            slice(round(box[2].start * wide / columns), round(box[2].stop * wide / columns)))


def does(now: np.ndarray, less: np.ndarray) -> dict[str, float]:
    """What a layer does to a picture, from the picture with it and without it."""
    return {"covers": round(float((np.abs(now - less).max(-1) > SEEN).mean()), 3),
            "adds": round(float((now - less).mean((0, 1)) @ measure.LUMA / 255), 3),
            "burnsOut": round(float(((now.min(-1) >= WHITE) & (less.min(-1) < WHITE)).mean()), 3)}


def _single(shoot: Callable[..., Image.Image], ids: list[str], box) -> dict[str, Any]:
    """What each of these layers does to the picture that `shoot(only=, without=)` takes: [all over it, inside a difference]. A layer that
    changes nothing that could be seen is only named."""
    whole = np.asarray(shoot(), np.int16)
    place, rows, unseen = _within(whole.shape[:2], box), {}, []
    for ident in ids:
        less = np.asarray(shoot(without=ident), np.int16)
        over, inside = does(whole, less), does(whole[place], less[place])
        if over["covers"]:
            rows[ident] = {key: [over[key], inside[key]] for key in over if key != "burnsOut" or over[key] or inside[key]}
        else:
            unseen.append(ident)
    return {"layers": rows, "unseen": unseen}


def watched(pictures) -> Seen:
    """`pictures`: (seconds, RGB array) one after another."""
    seconds, cells = [], []

    def noted():
        for at, picture in pictures:
            seconds.append(at)
            cells.append(compare.cells(Image.fromarray(picture)))
            yield at, picture

    track = movement.follow(noted())
    return Seen(seconds, cells, track)


def motion(reference: Seen, current: Seen | None = None) -> dict[str, Any]:
    """How a film changes and moves, or how two of them do. Of a film with too few pictures nobody can tell how fast something moves in it:
    then the movements are those of the reference alone."""
    beside = current.track if current and float(np.median(np.diff(current.seconds) if len(current.seconds) > 1 else 1)) <= FOLLOWS + 1e-6 else None
    out = {"changes": movement.changes(reference.track) if current is None else
           {"reference": movement.changes(reference.track), "current": movement.changes(current.track)},
           "moves": movement.moves(reference.track, beside, most=MOVES)}
    goes = movement.camera(reference.track)
    return {**out, "camera": goes} if goes else out


def distance(reference: Seen, current: Seen, chosen: list[int], empty: Image.Image) -> dict[str, Any]:
    """How far apart two films are, from 0 to 100, and how much of that comes from what. `chosen`: which pictures of the reference `current`
    has; `empty`: its stage with nothing on it."""
    found = compare.distances([reference.cells[at] for at in chosen], current.cells, compare.cells(empty), current.seconds)
    there = sum(most for _, most in found.values())
    parts = {name: 100 * apart / there if there else 0.0 for name, (apart, _) in found.items()}
    return {"value": round(sum(parts.values()), 1), "parts": {name: round(part, 1) for name, part in parts.items()}}


def together(distances: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The distance to several films as one."""
    if not distances:
        return None
    mean = lambda values: round(float(np.mean(values)), 1)
    return {"value": mean([one["value"] for one in distances]), "parts": {name: mean([one["parts"][name] for one in distances]) for name in distances[0]["parts"]}}


def _light(reference: Seen, take) -> float:
    """How brightly the stage has to be lit to be as bright as the place in a film. `take(daylight=)` shows it empty."""
    place = float(np.median(compare.usual(np.stack([one.mean for one in reference.cells]), compare.lasts(reference.seconds))))
    levels = [float(np.median(compare.cells(take(daylight=light)).mean)) for light in LIGHTS]
    return float(np.interp(place, levels, LIGHTS)) if levels[-1] > levels[0] else 0.0


def _evenly(count: int, room: int) -> list[int]:
    return sorted({round(i * (count - 1) / max(1, min(count, room) - 1)) for i in range(min(count, room))})


def _worst(found: list[compare.Difference]) -> list[tuple[int, int]]:
    """The moments that show these differences, and which one is the largest that a moment is the first to show. Every moment shows as much
    as one can of what those before it do not."""
    out, left = [], list(range(len(found)))
    shows = lambda at: [i for i in left if found[i].box[0].start <= at < found[i].box[0].stop]
    while left:
        at = max(sorted({found[i].moment for i in left}), key=lambda at: sum(found[i].weight for i in shows(at)))
        out.append((at, shows(at)[0]))
        left = [i for i in left if i not in shows(at)]
    return out


def hold(reference: Film, view, header, shoot, *, asked=(), check_cancelled=lambda: None, log=lambda text: None) -> Held:
    """`shoot(frame, size, camera, **options)` takes a picture of the effect. `asked` are stretches of the film, [from, to] in seconds, that
    whoever designs wants to see closely. Without a `view` nobody knows how the film was taken, and the pictures only stand side by side."""
    telling = {seconds: wanted(Image.open(path).convert("RGB"), view) for seconds, path in reference.moments}
    if not view:
        held = Held([])
        for seconds, picture in telling.items():
            check_cancelled()
            held.moments.append(Moment(seconds, picture, shoot(round(seconds * FPS), None, None)))
        return held
    small: list[np.ndarray] = []

    def cut():
        for seconds, picture in film.frames(reference.path):
            check_cancelled()
            picture = film.cut(picture, view["part"])
            small.append(film.small(picture))
            yield seconds, picture

    was = watched(cut())
    shape = next(iter(telling.values()))
    over = {}  # the empty stage after the effect has ended, by what is asked of the picture

    def take(frame, longer, **options):
        check_cancelled()
        size, camera = as_filmed(view, shape, longer)
        if frame < header["total"]:
            return shoot(frame, size, camera, **options)
        key = longer, *sorted(options.items())
        if key not in over:
            over[key] = shoot(frame, size, camera, **options)
        return over[key]

    lit = {"daylight": _light(was, lambda **options: take(header["total"], SMALL, **options))}
    counted = {**lit, "figures": ()}  # the people who show how large the effect is stand elsewhere than those of the film
    room, count = const("wait.effect_film"), len(was.seconds)
    lasts = sum(seconds * FPS < header["total"] for seconds in was.seconds)
    for _ in range(PACE):  # the first picture takes longer than those after it
        first = time.monotonic()
        take(round(was.seconds[lasts // 2] * FPS), movement.WIDE, **counted)
        pace = time.monotonic() - first
    share = min(1.0, room / max(1e-3, pace * lasts))
    chosen = _evenly(count, max(2, int(count * share)))
    if len(chosen) < count:
        log(tr("这台电脑渲染一帧要 {seconds} 秒，和参考视频逐帧比较时只取 {taken} 帧（共 {total} 帧）。想多取一些，可以在「设置 → 运行限制」里把「{limit}」改长",
               seconds=f"{pace:.1f}", taken=str(len(chosen)), total=str(count), limit=shown_limit("wait.effect_film")))
    now = watched((was.seconds[at], np.asarray(take(round(was.seconds[at] * FPS), movement.WIDE, **counted))) for at in chosen)
    held = Held([], moved=motion(was, now), distance=distance(was, now, chosen, take(header["total"], movement.WIDE, **counted)))
    seconds, cells = [round(was.seconds[at], 2) for at in chosen], ([was.cells[at] for at in chosen], now.cells)
    found = compare.differences(*cells, seconds)[:LARGEST]
    held.told = [{"mark": i, **compare.told(one, seconds, *cells)} for i, one in enumerate(found, 1)]
    worst, loud = _worst(found), max(compare.loudness(list(cells), seconds).values())
    close = film.closely(was.seconds, small, asked=asked, room=CLOSE)
    pictures = film.picked(reference.path, {*close, *(chosen[at] for at, _ in worst[:SHOWN])}, view["part"])

    def moment(at_second, picture, longer, telling=False):
        return Moment(at_second, picture, take(round(at_second * FPS), longer, **lit), telling)

    near = {round(was.seconds[at], 2): pictures[at] for at in close}
    held.moments = [moment(at, telling.get(at) or near[at], WIDE, at in telling) for at in sorted({*telling, *near})]
    for at, _ in sorted(worst[:SHOWN]):
        held.shown.append(_marked(moment(seconds[at], pictures[chosen[at]], LARGE), at, found, loud))
    for at, mark in sorted(worst[:DEEP]):
        frame = round(seconds[at] * FPS)
        ids = there(header, frame)
        held.layers.append({"seconds": seconds[at], "mark": mark + 1, **_single(lambda **options: take(frame, SMALL, **lit, **options), ids, found[mark].box)})
        held.alone += [Picture(f"{seconds[at]:g} s  {ident}", encoded(take(frame, SMALL, only=ident, daylight=ALONE))) for ident in ids]
    if worst[DEEP:]:
        log(tr("与参考不同的时刻有 {found} 个，逐层看了差别最大的 {looked} 个", found=str(len(worst)), looked=str(DEEP)))
    return held


def _joined(images: list[Image.Image], *, down: bool) -> Image.Image:
    """Pictures of one width below each other, or of one height beside each other, with a yellow line between them."""
    first, step = images[0], 4
    longer = sum(im.height if down else im.width for im in images) + step * (len(images) - 1)
    out, at = Image.new("RGB", (first.width, longer) if down else (longer, first.height), (255, 255, 0)), 0
    for im in images:
        out.paste(im, (0, at) if down else (at, 0))
        at += (im.height if down else im.width) + step
    return out


def pair(moment: Moment) -> bytes:
    """A moment of the reference above the same moment of the effect."""
    above, below = moment.reference, moment.current
    above = above.resize((below.width, max(1, round(above.height * below.width / above.width))), Image.Resampling.LANCZOS)
    return encoded(_joined([above, below], down=True))


def _marked(moment: Moment, at: int, found: list[compare.Difference], loud: float) -> Picture:
    """A moment of the reference, of the effect, and where they differ, with the marks of the differences that are told."""
    reference = moment.reference.resize(moment.current.size, Image.Resampling.LANCZOS)
    boxes = [(str(i), one.box) for i, one in enumerate(found, 1) if one.box[0].start <= at < one.box[0].stop]
    return Picture(f"{moment.seconds:g} s: REFERENCE, CURRENT, DIFFERENCE",
                   encoded(_joined([reference, moment.current, compare.picture(reference, moment.current, boxes, loud)], down=False)))
