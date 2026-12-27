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
from ..references import telling_moments
from . import compare, film, measure, movement, stage
from .schema import FPS, draws_at

WIDE = 400  # longer side of a picture that stands beside its reference
LARGE = 640  # of one that is shown with its differences
SMALL = 320  # and of one that shows or measures a single layer
SEEN = 6  # of 255: a smaller difference between two pictures is not visible
WHITE = 250  # of 255 in every channel: burnt out
CLOSE = 16  # moments of the busiest stretches, beside the telling ones
LARGEST = 12  # differences that are told, and marked in the pictures
SHOWN = 4  # moments that are shown large with their differences
DEEP = 3  # moments at which every single layer is looked at
PACE = 2  # pictures after which it is known how long one takes
# Until which share of the time for all of it the pictures are counted, those that stand beside each other are filmed, and single layers are
# looked at. Each has what the ones before it leave.
COUNTED, BESIDE, SINGLE = 0.5, 0.7, 1.0
EACH = 1.5  # whole pictures that take as long as those of one layer: one without it, and one of it alone, which is mostly quick
MOVES = 6  # movements that are told
FOLLOWS = 0.1  # seconds from one picture to the next up to which a movement can be followed
LIGHTS = (-1.0, -0.95, -0.85, -0.7, -0.4, 0.0, 0.25, 0.5, 0.75, 1.0)  # how the stage is lit to find out which light is the one of the reference: below 0 darker than its own night
DARKEST = 0.2  # of a film is darker than its place is taken to be: less may be a cut to black or something dark in front of everything
ALONE = 0.3  # light of the stage on which a layer is shown alone: dark ones and bright ones both stand out from it


HELP = {  # what the numbers mean, by the name they have in the task
    "distance": (
        "`distance` says how far CURRENT is from the reference, 0 is the same and 100 has nothing in common; `parts` how much of it comes from what, "
        "`change` from how the brightness goes up and down from one moment to the next. How the two places differ is only left out when `view` has a `quiet` second."),
    "differences": (
        "`differences` were counted on all pictures of both, the largest first: `what` CURRENT is, compared with the reference, from the first to the last of its `seconds`, "
        "in the part of the picture `across` and `up`. `darkest` and `brightest` are the ends of the brightness in that part. CURRENT stands on an empty stage that is lit about "
        "as brightly as the place of the video. How these two places differ is not counted when `view` has a second at which the video is `quiet`; without one a difference that "
        "lasts from the first to the last moment may be the place, which is not part of the effect. "
        "In the pictures DIFFERENCE light orange is where CURRENT is too bright, dark blue where it is too dark, pink where only its colour is another, grey where nothing differs that counts."),
    "layers": (
        "`layers` says for some of these moments what each layer of the current design does to the picture, as [all over it, inside the difference `mark`]: `covers` is the share it changes, "
        "`adds` the brightness it adds or, below 0, takes away, `burnsOut` the share that is burnt out to white only because of it. The `unseen` ones are there and change nothing."),
    "motion": (
        "`motion` was followed through all pictures. `changes`: what stands out from the place `begins` to grow, is `strongest` and `ends` to fade at these seconds; `from` and `to` are "
        "before it grows and when it is strongest, `covers` the share of the picture and `centre` its middle, across and up. `moves`: in this stretch and part of the picture things "
        "move so fast to the right and upwards, in widths of the picture a second, below 0 to the left and downwards, `reference` and `current` beside each other where both could be followed. `camera`: the camera of the video itself moves then and `goes` so far "
        "in all, on a `way` that is longer when it shakes; it is not in the other numbers."),
    "tried": (
        "`tried` are changes of the current design that were made before and taken back: with this `change` alone the reference was `farther` away by so much of `distance`. "
        "What it was after may still have been right and only gone too far, or be right in another way. null: it could not be done without others that were taken back. "
        "`moments` say when, one list for every reference video: in these `seconds` the change took the reference `farther` away, or below 0 brought it nearer, and where it shows "
        "the picture was `brighter` than the reference by so much of 1, below 0 darker. What is nearer at one time and farther at another is right there and wrong in its course: "
        "the same thing with another course may be what is missing."),
}
SHOWS = {
    "compare.png": "the telling moments, above REFERENCE, below CURRENT",
    "differences.png": "the moments that differ most. The numbers in DIFFERENCE are the `mark` of `differences`, without the people who show the size",
    "close.png": "moments close together, above REFERENCE, below CURRENT",
    "alone.png": "the `layers` of the current design that change the picture at those moments, each alone, on a stage with some light",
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
    track: movement.Track | None  # None where nobody asks how it moves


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


def there(header, frame, *, shakes: bool = False) -> list[str]:
    """The layers that have something to draw at a preview frame, in the order they are drawn. `shakes`: also those that only throw the camera."""
    return list(dict.fromkeys(draw["layer"] for draw in draws_at(header, frame) if shakes or draw["type"] != "shake"))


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


def _single(whole: Image.Image, without: Callable[[str], Image.Image], ids: list[str], box) -> dict[str, Any]:
    """What each of these layers does to the `whole` picture, which `without` takes with one of them left out: [all over it, inside a
    difference]. A layer that changes nothing that could be seen is only named."""
    whole = np.asarray(whole, np.int16)
    place, rows, unseen = _within(whole.shape[:2], box), {}, []
    for ident in ids:
        less = np.asarray(without(ident), np.int16)
        over, inside = does(whole, less), does(whole[place], less[place])
        if over["covers"]:
            rows[ident] = {key: [over[key], inside[key]] for key in over if key != "burnsOut" or over[key] or inside[key]}
        else:
            unseen.append(ident)
    return {"layers": rows, "unseen": unseen}


def watched(pictures, place: Image.Image | None = None) -> Seen:
    """`pictures`: (seconds, RGB array) one after another. `place`: one with nothing of the effect in it."""
    seconds, cells = [], []

    def noted():
        for at, picture in pictures:
            seconds.append(at)
            cells.append(compare.cells(Image.fromarray(picture)))
            yield at, picture

    track = movement.follow(noted(), None if place is None else np.asarray(place))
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


def apart(reference: Seen, current: Seen, chosen: list[int], empty: Image.Image, quiet: Image.Image | None = None) -> dict[str, np.ndarray]:
    """How far apart two films are, all together from 0 to 100, by what it comes from and for every moment what it has of it. `chosen`: which
    pictures of the reference `current` has; `empty`: its stage with nothing on it; `quiet`: the place of the reference, if that is known."""
    found = compare.distances([reference.cells[at] for at in chosen], current.cells, compare.cells(empty), current.seconds, quiet and compare.cells(quiet))
    most = sum(most.sum() for _, most in found.values())
    return {name: 100 * far / most if most else np.zeros(len(far)) for name, (far, _) in found.items()}


def distance(reference: Seen, current: Seen, chosen: list[int], empty: Image.Image, quiet: Image.Image | None = None) -> dict[str, Any]:
    """`apart` as one number and its parts, as they are shown."""
    parts = {name: float(part.sum()) for name, part in apart(reference, current, chosen, empty, quiet).items()}
    return {"value": round(sum(parts.values()), 1), "parts": {name: round(part, 1) for name, part in parts.items()}}


def together(distances: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The distance to several films as one."""
    if not distances:
        return None
    mean = lambda values: round(float(np.mean(values)), 1)
    return {"value": mean([one["value"] for one in distances]), "parts": {name: mean([one["parts"][name] for one in distances]) for name in distances[0]["parts"]}}


def _light(reference: Seen, quiet: Image.Image | None, take) -> float:
    """How brightly the stage has to be lit to be as bright as the place in a film. `take(daylight=)` shows it empty. While nobody knows a
    `quiet` picture of that place, the darkest moments of the film stand for it: what lights the place up is the effect."""
    if quiet is None:
        bright, share = [float(np.median(one.mean)) for one in reference.cells], compare.lasts(reference.seconds)
        order = np.argsort(bright)
        place = bright[order[np.searchsorted(np.cumsum(share[order]) / share.sum(), DARKEST)]]
    else:
        place = float(np.median(compare.cells(quiet).mean))
    levels = [float(np.median(compare.cells(take(daylight=light)).mean)) for light in LIGHTS]
    return float(np.interp(place, levels, LIGHTS)) if levels[-1] > levels[0] else 0.0


def evenly(count: int, room: int) -> list[int]:
    return sorted({round(i * (count - 1) / max(1, min(count, room) - 1)) for i in range(min(count, room))})


def telling(seen: Seen, room: int) -> list[int]:
    """As many moments of a film as there is room for, more of them where its picture changes. Each one weighs as much as the time it stands
    for (compare.lasts), so what is over after a few pictures is neither missed by chance nor counts for more than it is."""
    changes = np.abs(np.diff([one.mean for one in seen.cells], axis=0))
    return telling_moments([0.0, *changes.mean(axis=tuple(range(1, changes.ndim))).tolist()], room)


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


def hold(reference: Film, view, header, shoot, *, asked=(), share: float = 1.0, check_cancelled=lambda: None, log=lambda text: None) -> Held:
    """`shoot(frame, size, camera, **options)` takes a picture of the effect. `asked` are stretches of the film, [from, to] in seconds, that
    whoever designs wants to see closely, `share` is what this film has of the time for all of them. A computer that is too slow for
    everything looks at less, and `log` hears about it. Without a `view` nobody knows how the film was taken, and the pictures only stand
    side by side."""
    telling = {seconds: wanted(Image.open(path).convert("RGB"), view) for seconds, path in reference.moments}
    if not view:
        held = Held([])
        for seconds, picture in telling.items():
            check_cancelled()
            held.moments.append(Moment(seconds, picture, shoot(round(seconds * FPS), None, None)))
        return held
    room, begun, small = share * const("wait.effect_film"), time.monotonic(), []
    left = lambda until: until * room - (time.monotonic() - begun)  # seconds
    quiet = None if view.get("quiet") is None else film.at(reference.path, view["quiet"], view["part"])

    def cut():
        for seconds, picture in film.frames(reference.path):
            check_cancelled()
            picture = film.cut(picture, view["part"])
            small.append(film.small(picture))
            yield seconds, picture

    was = watched(cut(), quiet)
    shape = next(iter(telling.values()))
    took: dict[int, float] = {}  # seconds for the last picture of the effect, by its size
    over = {}  # the empty stage after the effect has ended, by what is asked of the picture

    def take(frame, longer, **options):
        check_cancelled()
        size, camera = as_filmed(view, shape, longer)
        if frame < header["total"]:
            first = time.monotonic()
            out = shoot(frame, size, camera, **options)
            took[longer] = max(1e-3, time.monotonic() - first)
            return out
        key = longer, *sorted(options.items())
        if key not in over:
            over[key] = shoot(frame, size, camera, **options)
        return over[key]

    lit = {"daylight": _light(was, quiet, lambda **options: take(header["total"], SMALL, **options))}
    counted = {**lit, "figures": ()}  # the people who show how large the effect is stand elsewhere than those of the film
    empty = take(header["total"], movement.WIDE, **counted)
    places = (quiet and compare.cells(quiet), compare.cells(empty))

    def moment(at_second, picture, longer, telling=False, **people):
        return Moment(at_second, picture, take(round(at_second * FPS), longer, **lit, **people), telling)

    held = Held([moment(at, picture, WIDE, True) for at, picture in telling.items()])
    count, playing = len(was.seconds), sum(seconds * FPS < header["total"] for seconds in was.seconds)
    for i in range(1, PACE + 1):  # the first picture takes longer than those after it
        take(round(was.seconds[playing * i // (PACE + 1)] * FPS), movement.WIDE, **counted)
    pace = took[movement.WIDE]
    chosen = evenly(count, max(2, int(count * min(1.0, left(COUNTED) / (pace * max(1, playing))))))
    if len(chosen) < count:
        log(tr("这台电脑渲染一帧要 {seconds} 秒，和参考视频逐帧比较时只取 {taken} 帧（共 {total} 帧）。想多取一些，可以在「设置 → 运行限制」里把「{limit}」改长",
               seconds=f"{pace:.1f}", taken=str(len(chosen)), total=str(count), limit=shown_limit("wait.effect_film")))
    now = watched(((was.seconds[at], np.asarray(take(round(was.seconds[at] * FPS), movement.WIDE, **counted))) for at in chosen), quiet and empty)
    held.moved, held.distance = motion(was, now), distance(was, now, chosen, empty, quiet)
    seconds, cells = [round(was.seconds[at], 2) for at in chosen], ([was.cells[at] for at in chosen], now.cells)
    found = compare.differences(*cells, seconds, places)[:LARGEST]
    held.told = [{"mark": i, **compare.told(one, seconds, *cells)} for i, one in enumerate(found, 1)]
    worst, loud = _worst(found), max(compare.loudness(list(cells), seconds, places).values())

    pictures = film.picked(reference.path, {chosen[at] for at, _ in worst[:SHOWN]}, view["part"])
    for at, _ in worst[:SHOWN]:
        if not held.shown or left(BESIDE) > 0:
            held.shown.append((at, _marked(moment(seconds[at], pictures[chosen[at]], LARGE, figures=()), at, found, loud, quiet and (quiet, empty))))
    held.shown = [picture for _, picture in sorted(held.shown, key=lambda one: one[0])]
    close = film.closely(was.seconds, small, asked=asked, room=CLOSE)
    fits = max(film.RUN, int(left(BESIDE) / took.get(WIDE, pace)))  # one stretch in any case: it may be one that was asked for
    if fits < len(close):
        close = film.closely(was.seconds, small, asked=asked, room=fits)
        short = True
    else:
        short = len(held.shown) < len(worst[:SHOWN])
    pictures = film.picked(reference.path, close, view["part"])
    near = {round(was.seconds[at], 2): pictures[at] for at in close}
    held.moments = sorted([*held.moments, *(moment(at, picture, WIDE) for at, picture in near.items() if at not in telling)], key=lambda one: one.seconds)

    for at, mark in worst[:DEEP]:
        frame = round(seconds[at] * FPS)
        ids = there(header, frame)
        whole = take(frame, SMALL, **lit)
        if EACH * len(ids) * took.get(SMALL, 0) > left(SINGLE):
            short = True  # one with fewer layers may still fit
            continue
        single = _single(whole, lambda ident: take(frame, SMALL, **lit, without=ident), ids, found[mark].box)
        held.layers.append({"seconds": seconds[at], "mark": mark + 1, **single})
        held.alone += [(seconds[at], Picture(f"{seconds[at]:g} s  {ident}", encoded(take(frame, SMALL, only=ident, daylight=ALONE)))) for ident in single["layers"]]
    held.layers.sort(key=lambda row: row["seconds"])
    held.alone = [picture for _, picture in sorted(held.alone, key=lambda one: one[0])]
    if short:
        log(tr("和参考视频比较的时间不够，少看了一些：并排对照了 {pairs} 个时刻，逐层看了 {looked} 个。想多看一些，可以在「设置 → 运行限制」里把「{limit}」改长",
               pairs=str(len(held.moments)), looked=str(len(held.layers)), limit=shown_limit("wait.effect_film")))
    elif worst[DEEP:]:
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


def _marked(moment: Moment, at: int, found: list[compare.Difference], loud: float, places) -> Picture:
    """A moment of the reference, of the effect, and where they differ, with the marks of the differences that are told."""
    reference = moment.reference.resize(moment.current.size, Image.Resampling.LANCZOS)
    boxes = [(str(i), one.box) for i, one in enumerate(found, 1) if one.box[0].start <= at < one.box[0].stop]
    return Picture(f"{moment.seconds:g} s: REFERENCE, CURRENT, DIFFERENCE",
                   encoded(_joined([reference, moment.current, compare.picture(reference, moment.current, boxes, loud, places)], down=False)))


def snapshots(checks, stills, shot, save=None):
    """Fixed camera in stage space. Each sample keeps its actual crop and frame beside the unaligned error image."""
    rows = []
    for i, check in enumerate(checks):
        path = stills[check["picture"]]
        if check["type"] == "style":
            if save:
                rows.append({**check, "status": "manual", "path": save(i, encoded(Image.open(path).convert("RGBA")))})
            continue
        with Image.open(path) as image:
            crop = wanted(image.convert("RGBA"), check)
        if min(crop.size) < 1:
            raise ValueError(f"referenceChecks[{i}].part: {crop.size} px")
        size, camera = as_filmed(check, crop, LARGE)
        reference = crop.resize(size, Image.Resampling.LANCZOS)
        layer = check["target"].get("id")
        current = opened(shot(check["frame"], *size, **camera, only=layer, figures=(), daylight=check["daylight"]))
        values, shift = compare.still(reference, current, check["mask"], check["limits"])
        missing = sorted(set(check["limits"]) - values.keys())
        failed = [key for key, value in values.items() if value > check["limits"][key]]
        row = {**check, "status": "unverified" if missing else "failed" if failed else "passed",
               "missing": missing, "failed": failed, "measured": values, "size": size, "camera": camera,
               "rawOffsetPx": shift, "alignment": "none"}
        if save:
            diff = compare.picture(reference, current)
            if check["mask"] == "alpha":
                diff = Image.composite(diff, Image.new("RGB", size), reference.getchannel("A"))
            row["path"] = save(i, encoded(_joined([reference.convert("RGB"), current, diff], down=True)))
        rows.append(row)
    return sorted(rows, key=lambda row: max(row.get("measured", {}).values(), default=-1), reverse=True)
