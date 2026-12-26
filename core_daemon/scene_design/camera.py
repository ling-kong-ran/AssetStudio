"""The cameras of a scene, solved from its shots: for every frame a place, a turn and a field of view.

Places are metres, x right, y up, z to the front. A turn is a quaternion [x, y, z, w] of a camera that looks along its -z
with y up. The view, the stills and every engine play exactly these numbers."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..i18n import tr
from ..store import Problem
from ..workflow import procs
from . import obstacles
from .bounds import PERSON, Cast
from .schema import FRAMING, SENSOR, standards

LOWEST = 0.05  # metres of a solved camera over the ground
NEAR = 0.05  # metres between a camera and the nearest thing it shows
MOMENTS = 240  # frames at which a camera that goes along looks at its subjects
CALM = 0.25  # seconds over which the way of a camera that goes along is evened out
ANGLE, SAME = 30.0, 1.6  # degrees a cut on the same subject needs, unless its size changes this many times
FAST = 1.5  # widths of the picture per second that a still thing may cross it
SHORT = 0.5  # seconds
HIDDEN, CUT = 0.25, 0.1  # shares of a subject
SUNK = 0.1  # metres
SIDES = (15, -15, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 150, -150, 180)


@dataclass(frozen=True)
class View:
    """A camera at one frame. `turn` has its right, up and back as columns."""
    position: np.ndarray
    turn: np.ndarray
    fov: float  # degrees from bottom to top
    focus: float  # metres along its axis


@dataclass
class Finding:
    code: str
    shot: str
    frame: int
    what: str

    def out(self) -> dict[str, Any]:
        return {"code": self.code, "shotId": self.shot, "frame": int(self.frame), "what": self.what}


# -------------------------------------------------------------------------------------------------------------- geometry
def fov(lens: dict[str, Any]) -> float:
    return float(np.degrees(2 * np.arctan(lens.get("sensor", SENSOR) / 2 / lens["mm"])))


def _rolled(right, up, back, roll):
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    return np.stack([right * c + up * s, up * c - right * s, back], 1)


def _towards(side, tilt, roll):
    """The turn of a camera that stands `side` degrees around the vertical axis from z and looks down by `tilt`."""
    a, b = np.radians([side, tilt])
    back = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    return _rolled(right, np.cross(back, right), back, roll)


def _looking(position, target, roll):
    back = position - target
    back = back / np.linalg.norm(back)
    right = np.cross([0.0, 1.0, 0.0], back)
    length = np.linalg.norm(right)
    # Straight up or down no direction is level; the picture then has x to the right.
    right = right / length if length > 1e-9 else np.array([1.0, 0.0, 0.0])
    return _rolled(right, np.cross(back, right), back, roll)


def quaternion(turn: np.ndarray) -> np.ndarray:
    m = turn
    # The largest of the four is found first, which keeps the others exact.
    four = np.array([1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2], 1 + np.trace(m)])
    i = int(four.argmax())
    rows = np.array([[four[0], m[1, 0] + m[0, 1], m[0, 2] + m[2, 0], m[2, 1] - m[1, 2]],
                     [m[1, 0] + m[0, 1], four[1], m[2, 1] + m[1, 2], m[0, 2] - m[2, 0]],
                     [m[0, 2] + m[2, 0], m[2, 1] + m[1, 2], four[2], m[1, 0] - m[0, 1]],
                     [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], four[3]]])
    return rows[i] / np.linalg.norm(rows[i])


def _turned(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mix(a: View, b: View, share: float) -> View:
    if share <= 0 or share >= 1:
        return a if share <= 0 else b
    p, q = quaternion(a.turn), quaternion(b.turn)
    dot = float(p @ q)
    q, dot = (-q, -dot) if dot < 0 else (q, dot)
    angle = np.arccos(min(dot, 1.0))
    turn = p + (q - p) * share if angle < 1e-4 else (np.sin((1 - share) * angle) * p + np.sin(share * angle) * q) / np.sin(angle)
    along = lambda u, v: u + (v - u) * share
    return View(along(a.position, b.position), _turned(turn / np.linalg.norm(turn)), along(a.fov, b.fov), along(a.focus, b.focus))


def seen(view: View, points: np.ndarray, shape: float) -> np.ndarray:
    """Where points are in the picture: [right, up] from -1 to 1 inside it, and the metres in front of the camera."""
    local = (points - view.position) @ view.turn
    away = -local[:, 2]
    high = np.tan(np.radians(view.fov) / 2) * np.where(np.abs(away) < 1e-9, 1e-9, away)
    return np.stack([local[:, 0] / (high * shape), local[:, 1] / high, away], 1)


def _fit(points, turn, high, shape, fill, offset):
    """The place from which the points fill `fill` of the picture in the direction that is reached first, their middle at
    `offset`. The camera only slides, so what stands nearer than the rest is seen as large as it will be."""
    across, up, near = (points @ turn).T
    half = np.array([high * shape, high])
    wanted = [(axis, (2 * o + fill) * h, (2 * o - fill) * h) for axis, h, o in zip((across, up), half, offset)]
    back = max([float(near.max()) + NEAR, *(((axis + r * near).max() - (axis + l * near).min()) / (r - l) for axis, r, l in wanted)])
    place = []
    for (axis, r, l), o, h in zip(wanted, offset, half):
        low, top = (axis + r * near).max() - r * back, (axis + l * near).min() - l * back
        low, top = min(low, top), max(low, top)
        for _ in range(30 if top - low > 1e-6 else 0):
            at = (low + top) / 2
            spread = (axis - at) / (back - near)
            low, top = (at, top) if spread.max() + spread.min() > 4 * o * h else (low, at)
        place.append((low + top) / 2)
    return turn @ np.array([*place, back])


# -------------------------------------------------------------------------------------------------------------- one shot
EASE = dict(linear=lambda u: u, out=lambda u: 1 - (1 - u) ** 2, smooth=lambda u: u * u * (3 - 2 * u), **{"in": lambda u: u * u})


def _between(a, b, share):
    if a is None or b is None:
        return b if share > 0 and b is not None else a
    if isinstance(a, list):
        return [x + (y - x) * share for x, y in zip(a, b)]
    return a + (b - a) * share


def _along(start: dict, end: dict, share: float, whole: dict) -> dict:
    """The fields of a shot on the way to where it goes. What cannot be mixed keeps its value."""
    out = dict(start)
    for key, value in end.items():
        if isinstance(value, (int, float, list)) and key != "subjects" and not isinstance(start.get(key), str):
            out[key] = _between(start.get(key, whole.get(key)), value, share)
    return out


AT_REST = standards(FRAMING)


def _part_of(points, height):
    """The points of one subject between two shares of its height, with both ends of that part."""
    low, high = points[:, 1].min(), points[:, 1].max()
    lo, hi = (low + (high - low) * share for share in height)
    inside = points[(points[:, 1] >= lo) & (points[:, 1] <= hi)]
    middle = (inside if len(inside) else points).mean(0)
    return np.concatenate([inside, [[middle[0], lo, middle[2]], [middle[0], hi, middle[2]]]])


def _outline(points, most=400):
    """Few points that reach as far as all of them."""
    if len(points) <= most:
        return points
    k = np.arange(most) + 0.5
    up, turn = 1 - 2 * k / most, k * np.pi * (1 + 5**0.5)
    level = np.sqrt(1 - up**2)
    return points[np.unique(np.argmax(points @ np.stack([np.cos(turn) * level, up, np.sin(turn) * level]), axis=0))]


def _evened(values, step):
    """Goes along with a way without its shaking. `step`: seconds between two rows."""
    reach = int(np.ceil(3 * CALM / step))
    if reach < 1 or len(values) < 3:
        return values
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) * step / CALM) ** 2)
    weights /= weights.sum()
    padded = np.concatenate([2 * values[:1] - values[reach:0:-1] if len(values) > reach else np.repeat(values[:1], reach, 0), values,
                             2 * values[-1:] - values[-2:-reach - 2:-1] if len(values) > reach else np.repeat(values[-1:], reach, 0)])
    return np.stack([np.convolve(padded[:, i], weights, "valid") for i in range(values.shape[1])], 1)


class _Subject:
    """What a shot is of: its points, and how the camera moves with them."""

    def __init__(self, cast: Cast, subjects, follow, first, last):
        self.names = subjects or cast.everything()
        self.turned = cast.front(self.names[0]) if subjects else 0.0
        fps = cast.scene["fps"]
        self.frames = np.array([first]) if follow == "start" else np.unique(np.linspace(first, last, min(MOMENTS, last - first + 1)).astype(int))
        self.sets = [cast.points(name, self.frames) for name in self.names] or [np.broadcast_to(PERSON, (len(self.frames), *PERSON.shape))]
        self.kept: dict[tuple, tuple] = {}
        self.step = float(np.mean(np.diff(self.frames))) / fps if len(self.frames) > 1 else 1.0

    def shape(self, height):
        """(way of the middle [moment, 3], points around it). A camera that goes along keeps its distance: the points are
        those of all moments together."""
        key = tuple(height)
        if key not in self.kept:
            whole = tuple(height) == (0.0, 1.0)
            at = []
            for i in range(len(self.frames)):
                procs.check_stop()
                at.append(np.concatenate([_outline(p[i] if whole else _part_of(p[i], height)) for p in self.sets]))
            middle = np.array([(p.min(0) + p.max(0)) / 2 for p in at])
            way = _evened(middle, self.step)
            self.kept[key] = way, _outline(np.concatenate([p - w for p, w in zip(at, way)]))
        return self.kept[key]

    def around(self, frame, height):
        way, points = self.shape(height)
        middle = np.array([np.interp(frame, self.frames, way[:, i]) for i in range(3)])
        return middle, points


class Solver:
    """A shot as a function of the frame."""

    def __init__(self, cast: Cast, shot: dict[str, Any], first: int, last: int, until: int):
        """`last` is where its move ends, `until` the last frame anybody asks for."""
        self.cast, self.shot, self.first, self.last = cast, shot, first, last
        self.shape = cast.scene["frame"]["width"] / cast.scene["frame"]["height"]
        self.move = (shot.get("move") or {}).get("to") or {}
        self.ease = EASE[shot["move"]["ease"]] if shot.get("move") else EASE["linear"]
        self.lifted = None  # degrees the ground keeps the camera from looking up
        framing = shot.get("frame")
        if framing:
            end = self.move.get("frame") or {}
            self.of = _Subject(cast, framing.get("subjects"), framing["follow"], first, max(first, until))
            self.then = _Subject(cast, end["subjects"], framing["follow"], first, max(first, until)) if end.get("subjects") else None

    def share(self, frame):
        return float(self.ease(np.clip((frame - self.first) / max(1, self.last - self.first), 0, 1))) if self.move else 0.0

    def _framed(self, of: _Subject, framing, lens, frame):
        middle, points = of.around(frame, framing["height"])
        high = np.tan(np.radians(fov(lens)) / 2)

        def stand(tilt):
            turn = _towards(of.turned + framing["side"], tilt, framing["roll"])
            return turn, middle + _fit(points, turn, high, self.shape, framing["fill"], framing["offset"])

        asked = framing["tilt"]
        turn, place = stand(asked)
        if place[1] < LOWEST and asked < 0 <= (middle + points).min(0)[1] + 1e-3:
            low, top = asked, 89.0
            for _ in range(24):
                half = (low + top) / 2
                low, top = (half, top) if stand(half)[1][1] < LOWEST else (low, half)
            turn, place = stand(top)
            self.lifted = max(self.lifted or 0.0, top - asked)
        return View(place, turn, fov(lens), float((place - middle) @ turn[:, 2]))

    def at(self, frame) -> View:
        share, shot = self.share(frame), self.shot
        lens = _along(shot["lens"], self.move.get("lens") or {}, share, {})
        if shot.get("frame"):
            framing = _along({**AT_REST, **shot["frame"]}, self.move.get("frame") or {}, share, AT_REST)
            view = self._framed(self.of, framing, lens, frame)
            if self.then:
                view = mix(view, self._framed(self.then, framing, lens, frame), share)
        else:
            pose = _along({"roll": 0.0, **shot["pose"]}, self.move.get("pose") or {}, share, {"roll": 0.0})
            place, target = np.array(pose["position"], float), np.array(pose["target"], float)
            view = View(place, _looking(place, target, pose["roll"]), fov(lens), float(np.linalg.norm(place - target)))
        focus = lens.get("focus", "subject")
        return view if focus == "subject" else View(view.position, view.turn, view.fov, float(focus))


# -------------------------------------------------------------------------------------------------------------- the whole scene
def spans(scene: dict[str, Any]) -> list[tuple[int, int]]:
    """(first, last) frame of every shot."""
    starts = [shot["from"] for shot in scene["shots"]] + [scene["frames"]]
    return [(a, b - 1) for a, b in zip(starts, starts[1:])]


def shot_at(scene: dict[str, Any], frame: float) -> int:
    return bisect.bisect_right([shot["from"] for shot in scene["shots"]], frame) - 1


class Baked:
    """The camera of every frame."""

    def __init__(self, cast: Cast):
        self.cast, scene = cast, cast.scene
        shots, self.spans = scene["shots"], spans(scene)
        after = [shots[i + 1].get("blend") or 0 if i + 1 < len(shots) else 0 for i in range(len(shots))]
        self.solvers = [Solver(cast, shot, a, b, min(b + n, scene["frames"] - 1)) for shot, (a, b), n in zip(shots, self.spans, after)]
        self.views: list[View] = []
        for i, (solver, (a, b)) in enumerate(zip(self.solvers, self.spans)):
            blend = shots[i].get("blend") or 0
            still = solver.at(a) if not solver.move and (not shots[i].get("frame") or shots[i]["frame"]["follow"] == "start") else None
            for frame in range(a, b + 1):
                procs.check_stop()
                view = still or solver.at(frame)
                if frame - a < blend:
                    view = mix(self.solvers[i - 1].at(frame), view, EASE["smooth"]((frame - a) / blend))
                self.views.append(view)
        self.cuts = [a for shot, (a, _) in zip(shots, self.spans) if a and not shot.get("blend")]

    def out(self) -> dict[str, Any]:
        """Plain numbers in one row after the other: three of `position`, four of `rotation`, one of `fov` and `focus` for
        each frame. Between two frames everything goes over evenly, except into a frame of `cuts`."""
        scene, turns = self.cast.scene, []
        for view in self.views:
            q = quaternion(view.turn)
            # Two neighbours on the same side, so that anything between them can be mixed.
            turns.append(-q if turns and turns[-1] @ q < 0 else q)
        plain = lambda values: [round(float(v), 6) for v in np.ravel(values)]
        return {"fps": scene["fps"], "frames": scene["frames"], "width": scene["frame"]["width"], "height": scene["frame"]["height"],
                "position": plain([v.position for v in self.views]), "rotation": plain(turns),
                "fov": plain([v.fov for v in self.views]), "focus": plain([v.focus for v in self.views]),
                "shots": [{"id": shot["id"], "from": a, "to": b, "fStop": shot["lens"].get("fStop")} for shot, (a, b) in zip(scene["shots"], self.spans)],
                "cuts": self.cuts}


def at(track: dict[str, Any], frame: int) -> dict[str, Any]:
    """The camera of one frame of a baked track, as the stills and the view take it."""
    return {"position": track["position"][3 * frame:3 * frame + 3], "rotation": track["rotation"][4 * frame:4 * frame + 4], "fov": track["fov"][frame]}


def solve(store, scene: dict[str, Any], frame: int) -> View:
    """The camera of one frame."""
    cast, i = Cast(store, scene), shot_at(scene, frame)
    a, b = spans(scene)[i]
    view = Solver(cast, scene["shots"][i], a, b, b).at(frame)
    blend = scene["shots"][i].get("blend") or 0
    if frame - a < blend:
        first, last = spans(scene)[i - 1]
        view = mix(Solver(cast, scene["shots"][i - 1], first, last, a + blend).at(frame), view, EASE["smooth"]((frame - a) / blend))
    return view


def bake(store, scene: dict[str, Any]) -> dict[str, Any]:
    """The camera of every frame of a scene that has passed its check, and what is wrong with the shots."""
    baked = Baked(Cast(store, scene))
    return {**baked.out(), "findings": [f.out() for f in findings(baked)]}


# -------------------------------------------------------------------------------------------------------------- what is wrong
class _Solid:
    """The surfaces of some actors at one frame, for rays."""

    def __init__(self, cast: Cast, names, frame):
        parts = [cast.surface(name, frame).triangles for name in names]
        self.names, self.ends = list(names), np.cumsum([len(p) for p in parts]) if parts else np.zeros(0, int)
        self.rays = obstacles.Rays(np.concatenate(parts) if parts else np.zeros((0, 3, 3)))

    def hidden(self, eye, points):
        """Which points something stands in front of, and whose surface it is (-1 for none)."""
        before = self.rays.before(eye, points)
        return np.where(before >= 0, np.searchsorted(self.ends, before, side="right"), -1)

    def around(self, eye):
        """The actor whose surface closes around a point, or None."""
        whose = np.searchsorted(self.ends, self.rays.around(eye), side="right")
        return self.names[int(np.bincount(whose).argmax())] if len(whose) else None


def _owner(subject):
    return subject if isinstance(subject, str) else subject["actor"]


def _measured(cast, solver, view, frame):
    """The points a shot promises to show, at one frame."""
    of = solver.then if solver.then and solver.share(frame) > 0.5 else solver.of
    framing = _along({**AT_REST, **solver.shot["frame"]}, solver.move.get("frame") or {}, solver.share(frame), AT_REST)
    sets = [cast.points(name, [frame])[0] for name in of.names]
    sets = [p if framing["height"] == [0.0, 1.0] else _part_of(p, framing["height"]) for p in sets]
    points = np.concatenate(sets) if sets else np.zeros((0, 3))
    return points, {_owner(name) for name in of.names}


def _in(picture):
    return (np.abs(picture[:, 0]) <= 1) & (np.abs(picture[:, 1]) <= 1) & (picture[:, 2] > 0)


def findings(baked: Baked) -> list[Finding]:
    """What a viewer would stumble over. Nothing is changed for it, except that a framed camera stays above the ground."""
    cast, scene, out = baked.cast, baked.cast.scene, []
    shape, fps = scene["frame"]["width"] / scene["frame"]["height"], scene["fps"]
    solid = {a["id"] for a in scene["actors"] if a["visible"]}
    named = {**{i: row["name"] for i, row in cast.actors.items()}, **{i: row["name"] for i, row in cast.items.items()}}
    first, stands = scene["shots"][0]["id"], None
    try:
        stands = obstacles.of(cast.store, scene["set"])
    except Problem as exc:
        out.append(Finding("SET_UNKNOWN", first, 0, tr("不知道布景有没有挡住镜头：{reason}", reason=exc)))
    ground = lambda at: float(stands.land.height(np.array([at], float))[0]) if stands else 0.0
    sunk = set()
    for shot, solver, (a, b) in zip(scene["shots"], baked.solvers, baked.spans):
        say = lambda code, frame, what: out.append(Finding(code, shot["id"], frame, what))
        if (b + 1 - a) / fps < SHORT:
            say("SHORT", a, tr("镜头只有 {n} 秒，来不及看清", n=round((b + 1 - a) / fps, 2)))
        if solver.lifted and solver.lifted > 0.5:
            say("GROUND", a, tr("相机会低于地面，仰视角度少了 {n}°，相机贴着地面往上看", n=round(solver.lifted)))
        moments = sorted({a, (a + b) // 2, b})
        for frame in moments:
            eye = baked.views[frame].position
            over = eye[1] - ground(eye[[0, 2]])
            if over < 0.02:
                say("UNDERGROUND", frame, tr("相机在地面以下（高度 {n} 米）", n=round(float(over), 2)))
                break
        for frame in moments:
            procs.check_stop()
            view = baked.views[frame]
            # A room is meant to be around the camera.
            inside = _Solid(cast, sorted(i for i in solid if cast.actors[i].get("role") != "environment"), frame).around(view.position)
            if inside or stands and stands.around(view.position):
                say("INSIDE", frame, tr("相机在「{name}」里面", name=named[inside] if inside else tr("布景")))
                break
        for ident in sorted(solid - sunk) if stands and stands.land.relief else ():
            for frame in moments:
                procs.check_stop()
                deep, height = _sunk(cast, ident, frame, ground)
                if deep > SUNK and cast.actors[ident].get("role") != "environment":
                    sunk.add(ident)
                    say("SUNK", frame, tr("「{name}」陷在起伏的地面里 {n} 米，把它的高度改成 {y} 就站在上面", name=named[ident], n=round(deep, 2), y=round(height, 2)))
                    break
        if shot.get("frame"):
            _shown(cast, baked, solver, (a, b), shape, solid, stands, named, say)
        else:
            view = baked.views[a]
            anything = [cast.points(name, [a])[0] for name in cast.everything()]
            if anything and not any(_in(seen(view, p, shape)).any() for p in anything):
                say("EMPTY", a, tr("画面里什么都没有"))
        _pace(baked, (a, b), shape, fps, say)
    _cuts(baked, shape, out)
    return [*(Finding("SIZE_UNKNOWN", first, 0, tr("不知道「{name}」有多大，取景时拿别的东西代替：{reason}", name=named[ident], reason=why))
              for ident, why in cast.unknown.items()), *out]


def _sunk(cast, ident, frame, ground):
    """How deep the feet of an actor are in the ground, and the height at which they would stand on it."""
    points = cast.points(ident, [frame])[0]
    low, high = points[:, 1].min(), points[:, 1].max()
    feet = points[points[:, 1] <= low + 0.1 * (high - low)]
    deep = ground(feet[:, [0, 2]].mean(0)) - float(low)
    return deep, cast.actors[ident]["y"] + deep


def _in_front(others, stands, eye, points):
    """Whose surface stands before each point: the number of one of `others`, behind them that of the set, or -1."""
    whose = others.hidden(eye, points)
    if stands:
        free = np.flatnonzero(whose < 0)
        whose[free[stands.hidden(eye, points[free])]] = len(others.names)
    return whose


def _shown(cast, baked, solver, span, shape, solid, stands, named, say):
    (a, b), shot = span, solver.shot

    def lost(frame):
        points = _measured(cast, solver, baked.views[frame], frame)[0]
        return 1 - float(_in(seen(baked.views[frame], points, shape)).mean()) if len(points) else 0.0

    frames = sorted({*np.linspace(a, b, min(b - a + 1, 2 + (b - a) * 4 // cast.scene["fps"])).astype(int)})
    blend = shot.get("blend") or 0
    shares = {}
    for frame in frames:
        procs.check_stop()
        if frame - a >= blend:
            shares[frame] = lost(frame)
    if shares:
        asked = next(iter(shares.values()))
        worst = max(shares, key=shares.get)
        if shares[worst] - asked > CUT:
            say("CUT_OFF", worst, tr("主体有 {n}% 走出了画面，可以改成一直跟随，或把画面留宽一些", n=round(100 * shares[worst])))
    for frame in sorted({a + min(blend, b - a), b}):
        procs.check_stop()
        points, own = _measured(cast, solver, baked.views[frame], frame)
        view = baked.views[frame]
        points = points[_in(seen(view, points, shape))]
        points = points[np.linspace(0, len(points) - 1, min(len(points), 300)).astype(int)] if len(points) else points
        others = _Solid(cast, sorted(solid - own), frame)
        whose = _in_front(others, stands, view.position, points)
        share = float((whose >= 0).mean()) if len(points) else 0.0
        if share <= HIDDEN:
            continue
        most = int(np.bincount(whose[whose >= 0]).argmax())
        name = named[others.names[most]] if most < len(others.names) else tr("布景")
        free = _free_side(cast, solver, others, stands, frame)
        say("HIDDEN", frame, tr("主体有 {n}% 被「{name}」挡住", n=round(100 * share), name=name)
            + (tr("；方位改成 {side}° 就看得见", side=free) if free is not None else ""))
        break


def _free_side(cast, solver, others, stands, frame):
    """The nearest side from which nothing stands before the subject."""
    framing = solver.shot["frame"]
    for turn in SIDES:
        procs.check_stop()
        side = round((framing["side"] + turn + 180) % 360 - 180)
        trial = Solver.__new__(Solver)
        trial.__dict__.update(solver.__dict__, shot={**solver.shot, "frame": {**framing, "side": side}}, move={}, lifted=None)
        view = trial.at(frame)
        points, _ = _measured(cast, trial, view, frame)
        points = points[np.linspace(0, len(points) - 1, min(len(points), 120)).astype(int)]
        if (_in_front(others, stands, view.position, points) >= 0).mean() < 0.05:
            return side
    return None


def _pace(baked, span, shape, fps, say):
    """How far a thing that stands still crosses the picture from one frame to the next."""
    a, b = span
    worst, when = 0.0, a
    for frame in range(max(a, 1) if a not in baked.cuts else a + 1, b + 1):
        was, now = baked.views[frame - 1], baked.views[frame]
        if was is now:
            continue
        marks = was.position - was.turn[:, 2] * np.array([[was.focus], [1000.0]])
        at = seen(now, marks, shape)
        step = np.where(at[:, 2] > 0, np.hypot(at[:, 0], at[:, 1] / shape) / 2, 1.0).max() * fps
        if step > worst:
            worst, when = float(step), frame
    if worst > FAST:
        say("FAST", when, tr("相机太快：画面每秒扫过 {n} 个画宽，看不清。给它更多时间，或少动一些", n=round(worst, 1)))


def _cuts(baked, shape, out):
    cast, scene = baked.cast, baked.cast.scene
    for frame in baked.cuts:
        i = shot_at(scene, frame)
        before, after = scene["shots"][i - 1], scene["shots"][i]
        if not before.get("frame") or not after.get("frame"):
            continue
        if {_owner(n) for n in baked.solvers[i - 1].of.names} != {_owner(n) for n in baked.solvers[i].of.names}:
            continue
        points = np.concatenate([cast.points(name, [frame])[0] for name in baked.solvers[i].of.names] or [PERSON])
        middle = (points.min(0) + points.max(0)) / 2
        a, b = baked.views[frame - 1], baked.views[frame]
        ways = [(v.position - middle) / np.linalg.norm(v.position - middle) for v in (a, b)]
        angle = float(np.degrees(np.arccos(np.clip(ways[0] @ ways[1], -1, 1))))
        sizes = [np.linalg.norm(points.max(0) - points.min(0)) / np.linalg.norm(v.position - middle) / np.tan(np.radians(v.fov) / 2) for v in (a, b)]
        if angle < ANGLE and max(sizes) / min(sizes) < SAME:
            out.append(Finding("JUMP", after["id"], frame, tr(
                "和上一个镜头是同一个主体，只差 {n}°，大小也差不多，切过去像跳了一下。方位差到 30° 以上，或让景别明显不同", n=round(angle))))
