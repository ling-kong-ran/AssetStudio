"""Of a change to a design, the parts that bring the effect closer to its reference videos. Whoever corrects a design changes many parts at
once, and a single one that goes too far hides what all the others put right. Here every part goes into the design by itself and is filmed
at the moments at which it can be seen; it stays unless the reference is farther away with it. Nobody is asked for that, and nothing here
knows what a part shows or is meant for: a part is what vfx/parts.py takes for one."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

import numpy as np
from PIL import Image

from ..const import const, shown as shown_limit
from ..formats import SpecError
from ..i18n import tr
from . import against, compare, film, parts, stage
from .review import travelled
from .schema import FPS

SIZE = 160  # longer side of a picture: compare.cells sees as much in it as in a larger one, which takes much longer without a graphics card
FEWEST = 12  # pictures of a film that still show what a part does
TURNS = 2  # times that a part is looked at: beside others that came in after it, one that did not help may do so and one that did may be too much
NOTICED = 0.01  # of the distance: it is not more exact than that, and within that whoever designed the change is right
SLIGHT = 0.1  # of what a part does to the distance: what it does at a time in less than that is not told


@dataclass
class Sifted:
    graph: dict[str, Any]
    parts: int  # in the change
    # {"change": a part as parts.FORMAT says it, "farther": the reference is with it, "moments": of every film, as `_Beside.course`}
    left: list[dict[str, Any]] = field(default_factory=list)


def singles(change: dict[str, Any]) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """A change as changes of one part each, with the layer when it is one. The order of the parts is not among them."""
    for name in parts.NAMED:
        for one, value in change.get(name, {}).items():
            yield None, {name: {one: value}}
    for one, value in change.get("design", {}).items():
        yield None, {"design": {one: value}}
    for name in parts.LISTS:
        for row in change.get(name, []):
            yield row["id"] if name == "layers" else None, {name: [row]}
    for name, gone in change.get("remove", {}).items():
        for one in gone:
            yield one if name == "layers" else None, {"remove": {name: [one]}}


def _back(part: dict[str, Any], old: dict[str, Any]) -> dict[str, Any] | None:
    """The part as it was in the `old` design. None: a field that it did not have cannot be taken away again."""
    (name, value), = part.items()
    if name == "design":
        return {name: {one: old["design"][one] for one in value}} if all(one in old["design"] for one in value) else None
    name, ids = next(iter(value.items())) if name == "remove" else (name, _called(part))
    held = parts.rows(old, name)
    was = [row for row in held if row["id"] in ids] if name in parts.LISTS else {one: held[one] for one in ids if one in held}
    return {name: was} if was else {"remove": {name: list(ids)}}


def _called(part: dict[str, Any]) -> list[str]:
    """The id or name of what a part puts into the design."""
    return [one["id"] if isinstance(one, dict) else one for name in (*parts.LISTS, *parts.NAMED) for one in part.get(name, [])]


def _together(changes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Changes of different parts as one."""
    out: dict[str, Any] = {}
    for change in changes:
        for name, value in change.items():
            if isinstance(value, list):
                out[name] = [*out.get(name, []), *value]
            else:
                held = out.setdefault(name, {})
                held.update({one: [*held.get(one, []), *rows] if name == "remove" else rows for one, rows in value.items()})
    return out


class _Beside:
    """A reference video and the effect beside it, seen as it was filmed."""

    def __init__(self, reference: against.Film, view, shot, check_cancelled) -> None:
        seconds, cells, shape = [], [], None
        for at, picture in film.frames(reference.path):
            check_cancelled()
            shape = Image.fromarray(film.cut(picture, view["part"]))
            seconds.append(at)
            cells.append(compare.cells(shape))
        self.was, self.shot = against.Seen(seconds, cells, None), shot
        self.quiet = None if view.get("quiet") is None else film.at(reference.path, view["quiet"], view["part"])
        self.size, self.camera = against.as_filmed(view, shape, SIZE)
        self.light = against._light(self.was, self.quiet, self._take)
        self.empty = self._take(self.light)
        self.chosen: list[int] = []
        self.now: dict[int, compare.Cells] = {}  # of the design as far as it is decided, by the number of the picture

    def _take(self, daylight: float, frame: int = -1, gone=(0.0, 0.0, 0.0)) -> Image.Image:
        camera = {name: tuple(np.add(point, gone).tolist()) for name, point in self.camera.items()}
        return against.opened(self.shot(frame, *self.size, **camera, figures=(), daylight=daylight))

    def frame(self, at: int) -> int:
        return round(self.was.seconds[at] * FPS)

    def look(self, at: int, header) -> compare.Cells:
        """After its end nothing is left of an effect."""
        frame = self.frame(at)
        return compare.cells(self._take(self.light, frame if frame < header["total"] else -1, travelled(header, frame)))

    def distances(self, cells: dict[int, compare.Cells]) -> np.ndarray:
        """How far the reference is from the design with these pictures in place of its own, for every chosen moment what it has of the sum."""
        seen = against.Seen([self.was.seconds[at] for at in self.chosen], [cells[at] if at in cells else self.now[at] for at in self.chosen], None)
        return sum(against.apart(self.was, seen, self.chosen, self.empty, self.quiet).values())

    def course(self, having: dict[int, compare.Cells], lacking: dict[int, compare.Cells]) -> list[dict[str, Any]]:
        """When a part takes the reference farther away and when it brings it nearer, from pictures of the same moments with it and without it:
        {"seconds": [first, last], "farther", "brighter": than the reference the picture is where the part changes it}."""
        does = self.distances(having) - self.distances(lacking)
        told = np.flatnonzero(np.abs(does) > SLIGHT * np.abs(does).max())
        places = (self.quiet and compare.cells(self.quiet), compare.cells(self.empty))
        out = []
        for run in np.split(told, np.flatnonzero(np.diff(np.sign(does[told]))) + 1):
            if not len(run) or abs(much := does[run[0]:run[-1] + 1].sum()) < SLIGHT * np.abs(does).sum():
                continue
            shows, lighter = [], []
            for at in (self.chosen[i] for i in run if self.chosen[i] in having):
                shows.append(np.abs(having[at].mean - lacking[at].mean))
                lighter.append(compare.brighter(self.was.cells[at], having[at], places))
            brighter = float(np.average(lighter, weights=shows)) if np.sum(shows) > 0 else 0.0
            out.append({"seconds": [round(self.was.seconds[self.chosen[i]], 2) for i in (run[0], run[-1])], "farther": round(float(much), 2), "brighter": round(brighter, 2)})
        return out


def _names(value: Any, words: set[str]) -> bool:
    if isinstance(value, dict):
        return any(_names(one, words) for one in value.values())
    return any(_names(one, words) for one in value) if isinstance(value, list) else isinstance(value, str) and value in words


def _shows(header, graph, layer: str | None) -> Callable[[int], bool]:
    """Whether a part can be seen at a frame: a layer while it or one that names it is there, anything else always."""
    if layer is None:
        return lambda frame: True
    bound, known = {layer}, 0
    while len(bound) > known:
        known = len(bound)
        bound |= {row["id"] for row in graph["layers"] if _names(row, bound)}
    return lambda frame: not bound.isdisjoint(against.there(header, frame, shakes=True))


def _in_order(ids: list[str], wanted: list[str]) -> list[str]:
    """`ids` in the order of `wanted`; one that is not in it stays behind the one before it."""
    out = [one for one in wanted if one in ids]
    for at, one in enumerate(ids):
        if one not in out:
            out.insert(out.index(ids[at - 1]) + 1 if at else 0, one)
    return out


def _joined(part: dict[str, Any], others: dict[str, dict[str, Any]]) -> list[str]:
    """Which of the `others`, parts by their id or name, this one names, with those that they name."""
    out: list[str] = []
    asks = [part]
    while asks:
        one = asks.pop()
        more = [name for name, other in others.items() if name not in out and other is not part and _names(one, {name})]
        out += more
        asks += [others[name] for name in more]
    return out


def sift(old: dict[str, Any], new: dict[str, Any], films: list[against.Film], view: dict[str, Any], make: Callable[[dict[str, Any]], Any], *,
         check_cancelled=lambda: None, log=lambda text: None) -> Sifted:
    """`old` with the parts of `new` that keep the distance to the `films` or shorten it, or all of `new` when that is nearer still. Both have
    the pictures of their textures. `make` compiles a design and raises SpecError for one that is not whole. A computer that is too slow for
    everything looks at fewer pictures, and in the end at several parts together; `log` hears about both."""
    change = parts.between(old, new)
    # What is new under a name shows nothing by itself: it comes in with a part that names it.
    fresh = {one: {name: {one: value}} for name in parts.NAMED for one, value in change.get(name, {}).items() if one not in parts.rows(old, name)}
    tries = [(layer, part) for layer, part in singles(change) if part not in fresh.values()]
    if len(tries) < 2:
        return Sifted(new, len(tries))
    room, begun, count = const("wait.effect_parts"), time.monotonic(), len(tries)
    left = lambda: room - (time.monotonic() - begun)  # seconds
    graph, compiled, goal = old, make(old), make(new)

    def put(part: dict[str, Any]) -> tuple[dict[str, Any], Any] | None:
        """The design with this part and its compiled form, None when it is not whole."""
        lacks = [fresh[one] for one in _joined(part, fresh) if not any(one in parts.rows(graph, name) for name in fresh[one])]
        other, wrong = parts.put(_together([*lacks, part]), graph)
        try:
            return None if wrong else (other, make(other))
        except SpecError:
            return None

    with stage.stage(effects=[stage.Effect(compiled.pack())], check_cancelled=check_cancelled) as shot:
        beside = [_Beside(one, view, shot, check_cancelled) for one in films]
        mean = lambda cells: float(sum(one.distances(those).sum() for one, those in zip(beside, cells)) / len(beside))
        course = lambda having, lacking: [one.course(*both) for one, *both in zip(beside, having, lacking)]
        for one in beside:
            one.chosen = against.evenly(len(one.was.seconds), FEWEST)
        now = [{at: one.look(at, compiled.header) for at in one.chosen} for one in beside]
        first = time.monotonic()
        shot.change(stage.Effect(goal.pack()))
        load, first = time.monotonic() - first, time.monotonic()
        full = [{at: one.look(at, goal.header) for at in one.chosen} for one in beside]
        pace = (time.monotonic() - first) / sum(map(len, full))
        # As many pictures as there is time for: every try takes those at which its part can be seen.
        seen = [(_shows(compiled.header, old, layer), _shows(goal.header, new, layer)) for layer, _ in tries]
        takes = sum(any(shows(one.frame(at)) for shows in both) for both in seen for one in beside for at in range(len(one.was.seconds)))
        share = max(0.0, left() / TURNS - load * count) / max(1e-6, pace * takes)
        for one, those in zip(beside, full):
            one.chosen = against.evenly(len(one.was.seconds), max(FEWEST, int(min(1.0, share) * len(one.was.seconds))))
            those.update({at: one.look(at, goal.header) for at in one.chosen if at not in those})
        if share < 1:
            log(tr("逐项比较这次修改时，每段参考视频取 {taken} 帧。想多取一些，可以在「设置 → 运行限制」里把「{limit}」改长",
                   taken=str(max(len(one.chosen) for one in beside)), limit=shown_limit("wait.effect_parts")))
        shot.change(stage.Effect(compiled.pack()))
        for one, those in zip(beside, now):
            those.update({at: one.look(at, compiled.header) for at in one.chosen if at not in those})
            one.now = those
        far, whole = mean(now), mean(full)
        nearest = far

        def tried(layer: str | None, part: dict[str, Any], most: float) -> tuple[float | None, list, list]:
            """How far the reference is with the part, which is taken in when that is not more than `most`, and the pictures with it and those
            of the same moments without it. None: it cannot be done alone."""
            nonlocal graph, compiled, far, nearest
            check_cancelled()
            made = put(part)
            if made is None:
                return None, [], []
            shot.change(stage.Effect(made[1].pack()))
            both = _shows(compiled.header, graph, layer), _shows(made[1].header, made[0], layer)
            cells = [{at: one.look(at, made[1].header) for at in one.chosen if any(shows(one.frame(at)) for shows in both)} for one in beside]
            found, without = mean(cells), [{at: one.now[at] for at in those} for one, those in zip(beside, cells)]
            if found <= most:
                (graph, compiled), far, nearest = made, found, min(found, nearest)
                for one, those in zip(beside, cells):
                    one.now.update(those)
            return found, cells, without

        no_farther = lambda: nearest * (1 + NOTICED)
        # The parts that are not in the design, with how much farther the reference is with them and when.
        waiting: dict[int, tuple[float | None, list]] = dict.fromkeys(range(count), (None, []))
        late: list[int] = []
        for turn in range(TURNS):
            for at, (layer, part) in enumerate(tries):
                if left() < 0:
                    late = list(range(at, count))
                    break
                before, most, along = far, no_farther(), []
                if at not in waiting:  # it is in, or came in with one that names it
                    if turn and far and (back := _back(part, old)):
                        found, lacking, having = tried(layer, back, far * (1 - NOTICED))
                        if found is not None and found <= before * (1 - NOTICED):
                            waiting[at] = before - found, course(having, lacking)
                    continue
                found, having, lacking = tried(layer, part, most)
                if found is None:  # perhaps with the other changes that it names
                    others = {one: other for other in waiting for one in _called(tries[other][1])}
                    along = list({others[one] for one in _joined(part, {one: tries[other][1] for one, other in others.items()})})
                    if along:
                        found, having, lacking = tried(None, _together([*(tries[other][1] for other in along), part]), most)
                if found is not None and found <= most:
                    for one in (at, *along):
                        del waiting[one]
                else:
                    waiting[at] = (None, []) if found is None else (found - before, course(having, lacking))
            if late or len(waiting) == count:
                break
        if late and turn:
            log(tr("逐项比较的时间不够，有 {count} 处修改没有复查。想复查，可以在「设置 → 运行限制」里把「{limit}」改长",
                   count=str(len(late)), limit=shown_limit("wait.effect_parts")))
        elif late := [at for at in late if at in waiting]:
            log(tr("逐项比较的时间不够，剩下的 {count} 处修改合在一起比较。想逐项比较，可以在「设置 → 运行限制」里把「{limit}」改长",
                   count=str(len(late)), limit=shown_limit("wait.effect_parts")))
            before, most, rest = far, no_farther(), _together(tries[at][1] for at in late)
            found, having, lacking = tried(None, rest, most)
            waiting = {at: farther for at, farther in waiting.items() if at not in late}
            if found is None or found > most:
                tries.append((None, rest))
                waiting[count] = (None, []) if found is None else (found - before, course(having, lacking))
        for name in parts.LISTS:
            ids = [row["id"] for row in parts.rows(graph, name)]
            wanted = _in_order(ids, [row["id"] for row in parts.rows(new, name)])
            if wanted != ids:
                tried(None, {"order": {name: wanted}}, no_farther())
    if whole < far:
        return Sifted(new, count)
    # A moment or a place with a name is there for the game too.
    for part in fresh.values():
        if "textures" not in part and not any(set(rows) <= set(parts.rows(graph, name)) for name, rows in part.items()) and (made := put(part)):
            graph = made[0]
    return Sifted(graph, count, [{"change": tries[at][1], "farther": farther and round(farther, 2), **({"moments": when} if when else {})}
                                 for at, (farther, when) in waiting.items()])


def snapshots(old, new, checks, stills, make, *, check_cancelled, log):
    """Remove harmful edits against the original fixed frames, keeping a real new proposal.
    A fully rejected change remains a measured draft. Only a person may restore an older version."""
    edits = list(singles(parts.between(old, new)))
    if len(edits) < 2:
        return Sifted(new, len(edits))
    current = make(new)
    begun = time.monotonic()
    with stage.stage(effects=[stage.Effect(current.pack())], check_cancelled=check_cancelled) as shot:
        def score():
            rows = against.snapshots(checks, stills, shot)
            failed = sum(r["required"] and r["status"] != "passed" for r in rows)
            distance = sum(max(0, r["measured"].get(k, 1) - limit) for r in rows for k, limit in r["limits"].items())
            return failed, distance

        best, graph, rejected = score(), new, []
        for i, (_, edit) in enumerate(edits):
            check_cancelled()
            if time.monotonic() - begun > const("wait.effect_parts"):
                log(tr("逐项比较的时间不够，有 {count} 处修改没有复查。想复查，可以在「设置 → 运行限制」里把「{limit}」改长",
                       count=str(len(edits) - i), limit=shown_limit("wait.effect_parts")))
                break
            reverse = _back(edit, old)
            if not reverse:
                continue
            candidate, wrong = parts.put(reverse, graph)
            if wrong or not parts.between(old, candidate):
                continue
            try:
                compiled = make(candidate)
            except SpecError:
                continue  # This edit cannot be removed on its own.
            shot.change(stage.Effect(compiled.pack()))
            result = score()
            if result < best:
                rejected.append({"change": edit, "farther": best[1] - result[1]})
                best, graph = result, candidate
        return Sifted(graph, len(edits), rejected)
