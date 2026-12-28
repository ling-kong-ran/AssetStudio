"""From a design to a motion: every body part follows its own keys, the limbs reach for their targets, planted feet stay
where they are, and what a design leaves out is done by the clip it starts from or by a relaxed standing body."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import curves
from .limbs import ANKLE, BALL, FINGERS, SIDES, arm, curled, heel_up, knee_way, leg, leg_length, names_of, on_ground, standing
from .rig import FPS, ID, PLACE, STEP, X, Y, Z, Motion, about, between, dot, frame, frame_index, inv, mix, mul, rot, turned, unit

GRAVITY = 9.81
# Where a point given in a body part's own space counts from, in the rest pose.
ORIGIN = {"hips": np.array([0, 0.93, 0.0]), "chest": np.array([0, 1.44, 0.0]), "head": np.array([0, 1.65, 0.03])}
JOINT = {"hips": "Hips", "chest": "Spine2", "head": "Head"}
SPACES = ("path", "world", "hips", "chest", "head", "leftHand", "rightHand")  # besides "free"
LAST = ("gaze", "leftHand", "rightHand")  # solved when the rest of the body is
TRUNK = ("Spine", "Spine1", "Spine2")


@dataclass
class Solved:
    motion: Motion
    times: np.ndarray
    path: np.ndarray  # (frames, 3), the body's place on the ground
    # Per frame: how far the finished motion lies from where everything here is told, because it is kept in place.
    shift: np.ndarray
    # Per foot: (from, to) seconds it is planted. A foot that is missing has no keys in the design.
    planted: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    # Per frame: metres a limb misses its target by, and degrees a hand stays off its direction.
    short: dict[str, np.ndarray] = field(default_factory=dict)
    off: dict[str, np.ndarray] = field(default_factory=dict)
    # Per foot without keys: metres per second it slides over the ground while it stands, 0 in the air.
    slide: dict[str, np.ndarray] = field(default_factory=dict)
    # Per hand: the middle of the closed hand and (frames, 3, 3) with its palm, thumb and finger directions in rows.
    hands: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @property
    def ground(self):
        return self.motion.ground


def closed_hand(motion: Motion, side: str) -> tuple[np.ndarray, np.ndarray]:
    """The middle of the closed hand per frame, and its palm, thumb and finger directions in rows."""
    hand = names_of(side)["Hand"]
    return hand_frame(side, motion.places((hand,))[hand], motion.turn(hand))


def hand_frame(side, wrist, turn, scale=1.0):
    """Locate the design's grip space from a wrist position and world turn relative to the aligned rest pose."""
    axes = np.stack([rot(turn, -Y), rot(turn, Z), rot(turn, X * SIDES[side])], axis=1)
    return wrist + np.einsum("j,fji->fi", np.array([0.03, 0, 0.085]) * scale, axes), axes


# ---------------------------------------------------------------- keys in moving spaces
@dataclass
class _Space:
    origin: np.ndarray  # (frames, 3)
    axes: np.ndarray  # (frames, 3, 3): the space's directions, in rows

    def point(self, value):
        return self.origin + self.way(value)

    def way(self, value):
        return np.einsum("j,fji->fi", np.asarray(value, float), self.axes)


def _space(origin, turn):
    return _Space(origin, np.stack([rot(turn, axis) for axis in (X, Y, Z)], axis=1))


@dataclass
class _Clock:
    """The frames, and what one round of a loop does to the ground: what was at `begin` is at `end` afterwards, and all of
    it has turned by `turn` degrees to the left."""
    seconds: float
    loop: bool
    begin: np.ndarray
    end: np.ndarray
    turn: float

    @property
    def times(self):
        return np.arange(frame_index(self.seconds) + 1) / FPS

    def rounds(self, count):
        """(key, round) in the order of time: a loop also needs the keys of the rounds before and after."""
        return [(k, r) for r in ((-1, 0, 1) if self.loop else (0,)) for k in range(count)]

    def ground(self, point, round_):
        """A place `round_` rounds later."""
        for _ in range(abs(round_)):
            point = self.way(point - self.begin, 1) + self.end if round_ > 0 else self.way(point - self.end, -1) + self.begin
        return point

    def way(self, direction, round_):
        return rot(about(Y, self.turn * round_), direction)

    def around(self, series, later):
        """A series over the frames, in a loop with the round before and the one after. `later(part, round)`: what it is there."""
        return np.concatenate([later(series[:-1], -1), series[:-1], later(series, 1)]) if self.loop else series

    def within(self, series):
        """The frames themselves out of what `around` gives."""
        return series[len(self.times) - 1:2 * len(self.times) - 1] if self.loop else series


def _in_time(keys, clock):
    """(key, round, second). The last key of a looping path is the first one of its next round."""
    rows = [(keys[k], r, keys[k]["t"] + r * clock.seconds) for k, r in clock.rounds(len(keys))]
    return [row for i, row in enumerate(rows) if i == 0 or row[2] - rows[i - 1][2] > 1e-6]


def _follow(keys, clock, value, at=None):
    """The curve through `value(key)` of all keys."""
    rows = _in_time(keys, clock)
    return curves.through([time for *_, time in rows], [value(key) for key, *_ in rows], [key.get("ease", "smooth") for key, *_ in rows],
                          clock.times if at is None else at)


def _passed(times, points, eases, i, axes):
    """(incoming, outgoing) speed in key i along `axes`, the directions of its own space in rows. Seen from there, a design
    that is turned as a whole gives the same motion, turned."""
    # A hit's incoming velocity uses the preceding key's outgoing tangent.
    window = [j for j in (i - 2, i - 1, i, i + 1) if 0 <= j < len(times)]
    into, out = curves.slopes(times[window], points[window] @ axes.T, [eases[j] for j in window])
    return into[window.index(i)], out[window.index(i)]


def _led(times, places, faces, eases, at):
    """The curve through places of the world, each of them passed as seen from the direction faced there."""
    times, places, (into, out) = np.array(times), np.array(places), np.zeros((2, len(times), 3))
    for i, face in enumerate(faces):
        axes = np.stack([rot(about(Y, np.array([face])), axis)[0] for axis in (X, Y, Z)])
        into[i], out[i] = (speed @ axes for speed in _passed(times, places, eases, i, axes))
    return curves.through(times, places, None, at, into=into, out=out)


def _path(keys, clock):
    """The body's place on the ground and the degrees it faces to the left."""
    rows = _in_time(keys, clock)
    times, eases = [at for *_, at in rows], [key.get("ease", "smooth") for key, *_ in rows]
    faces = np.array([key["face"] + r * clock.turn for key, r, _ in rows], float)
    places = [clock.ground(_flat(key["at"]), r) for key, r, _ in rows]
    return _led(times, places, faces, eases, clock.times), curves.through(times, faces[:, None], eases, clock.times)[:, 0]


def _flat(at):
    return np.array([at[0], 0.0, at[1]])


def _swung(moved, start, end, centre, toward):
    """Leads a way that would pass close by `centre` around it, as an arm swings around its shoulder. Where two keys lie on
    opposite sides, it goes around on the side of `toward`. Keys less than 60 degrees apart are left alone."""
    a, b = unit(start - centre), unit(end - centre)
    apart = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))
    far = (np.linalg.norm(start - centre, axis=1) + np.linalg.norm(end - centre, axis=1)) / 2
    middle = unit(a + b + 0.8 * curves.rise((apart - 90) / 90)[:, None] * toward) * far[:, None]
    way = end - start
    done = np.clip(np.sum((moved - start) * way, axis=1) / np.maximum(np.sum(way * way, axis=1), 1e-9), 0, 1)
    share = 16 * (done * (1 - done)) ** 2 * curves.rise((apart - 60) / 60)
    return moved + share[:, None] * (centre + middle - (start + end) / 2)


def _reach(keys, clock, spaces, given, *, swing=None):
    """The curve through keys that may each lie in another space. `given(k)` is ("point" | "way", space, value) or a
    ready (frames, 3) series. Between two keys of one space the curve moves along with that space. `swing`: the centre
    it goes around and the side for keys that lie opposite each other, both (frames, 3)."""
    frames, last = clock.times, len(clock.times) - 1
    rows = clock.rounds(len(keys))
    times = np.array([keys[k]["t"] + r * clock.seconds for k, r in rows])
    eases = [keys[k].get("ease", "smooth") for k, _ in rows]
    of = [given(k) for k in range(len(keys))]

    def series(k, r):
        if isinstance(of[k], np.ndarray):
            return of[k]
        kind, name, value = of[k]
        if name != "world":
            return getattr(spaces[name], kind)(value)
        value = np.asarray(value, float)
        return np.tile(clock.ground(value, r) if kind == "point" else clock.way(value, r), (last + 1, 1))

    values = [series(*row) for row in rows]
    speeds = {}
    for i, (k, r) in enumerate(rows):
        if r or isinstance(of[k], np.ndarray):
            continue
        # How fast the key is passed, as seen from its own space at that moment; in the world from where the body faces.
        at, still = min(last, frame_index(keys[k]["t"])), of[k][1] == "world"
        axes = spaces["path" if still else of[k][1]].axes[at]
        speeds[k] = [own @ axes if still else own for own in _passed(times, np.array([way[at] for way in values]), eases, i, axes)]

    def speed(k, r, side):
        if k not in speeds:
            return np.zeros((last + 1, 3))
        own = speeds[k][side]
        return np.tile(clock.way(own, r), (last + 1, 1)) if of[k][1] == "world" else spaces[of[k][1]].way(own)

    result = np.where((frames <= times[0])[:, None], values[0], values[-1])
    for i in range(len(rows) - 1):
        here = (frames >= times[i]) & (frames < times[i + 1])
        if here.any():
            step = times[i + 1] - times[i]
            a, da, b, db = curves.weights((frames[here] - times[i]) / step, step)
            moved = (a * values[i][here] + da * speed(*rows[i], 1)[here]
                     + b * values[i + 1][here] + db * speed(*rows[i + 1], 0)[here])
            straight = swing is None or "linear" in (eases[i], eases[i + 1])
            result[here] = moved if straight else _swung(moved, values[i][here], values[i + 1][here], swing[0][here], swing[1][here])
    return result


def _arc(a, b, middle, side):
    """A turn in degrees in the starting hand's frame. Follow the same arc while its
    moving coordinate systems pass a half turn, a whole turn or one another."""
    q = mul(inv(a), b)
    # The axis is a line until we give the angle its sign. Orient successive lines
    # consistently, interpolating the axis only where a whole turn leaves it undefined.
    valid = np.flatnonzero(np.linalg.norm(q[:, :3], axis=1) > 1e-9)
    if not len(valid):
        return np.zeros_like(q[:, :3])
    axis = unit(q[valid, :3])
    axis[1:] *= np.cumprod(np.where(dot(axis[:-1], axis[1:]) < 0, -1, 1), axis=0)
    if len(valid) < len(q):
        axis = unit(np.stack([np.interp(np.arange(len(q)), valid, part) for part in axis.T], axis=1))

    # Choose the shorter turn at the midpoint. If both arcs are equal, the sign
    # convention in these local axes makes a reflected pair of hands turn in mirror.
    w = q[middle, 3]
    if abs(w) < 1e-9:
        axial = q[middle, :3] * [SIDES[side], SIDES[side], 1]
        w = axial[np.flatnonzero(np.abs(axial) > 1e-9)[0]]
    if w < 0:
        q = -q
    theta = 2 * np.arctan2(dot(axis, q[:, :3])[:, 0], q[:, 3])
    angle = np.unwrap(theta)
    return axis * np.degrees(angle - angle[middle] + theta[middle])[:, None]


def _palm(keys, clock, spaces, side):
    """A complete pair of axes describes one rotation. Interpolating them independently could
    leave no thumb or two parallel axes between perfectly valid keys."""
    if not any("thumb" in key and "fingers" in key for key in keys):
        return None, {}
    rows, times = clock.rounds(len(keys)), clock.times
    at = np.array([keys[k]["t"] + r * clock.seconds for k, r in rows])
    eases = [keys[k].get("ease", "smooth") for k, _ in rows]

    def turn(key, r):
        if not ("thumb" in key and "fingers" in key):
            return None
        space = key["in"]
        if space == "world":
            q = frame(clock.way(key["thumb"], r), clock.way(key["fingers"], r))
            return np.broadcast_to(q, (len(times), 4))
        return frame(spaces[space].way(key["thumb"]), spaces[space].way(key["fingers"]))

    turns = [turn(keys[k], r) for k, r in rows]
    arcs = [None if a is None or b is None else _arc(a, b, np.argmin(abs(times - (at[i] + at[i + 1]) / 2)), side)
            for i, (a, b) in enumerate(zip(turns, turns[1:]))]

    # Angular tangents in the hand's own frame. Evaluate each once at its key, including
    # across the seam of a loop. There is no prescribed rate on an interval with a free axis.
    speeds = {}
    for i, (k, r) in enumerate(rows):
        if r or turns[i] is None:
            continue
        sample = np.argmin(abs(times - at[i]))
        lo, hi = max(0, i - 2), min(len(rows), i + 2)
        steps = [np.zeros(3)] + [np.zeros(3) if arc is None else arc[sample] for arc in arcs[lo:hi - 1]]
        speeds[k] = [v[i - lo] for v in curves.slopes(at[lo:hi], np.cumsum(steps, axis=0), eases[lo:hi])]

    def advance(delta, weight):
        return about(unit(delta), np.linalg.norm(delta, axis=-1) * weight[:, 0])

    value, own = np.tile(ID, (len(times), 1)), np.zeros(len(times), bool)
    for i, here in ((0, times <= at[0]), (-1, times >= at[-1])):
        if turns[i] is not None:
            own[here], value[here] = True, turns[i][here]
    for i, arc in enumerate(arcs):
        here = (times >= at[i]) & (times <= at[i + 1])
        if arc is not None and here.any():
            step = at[i + 1] - at[i]
            _, da, b, db = curves.weights((times[here] - at[i]) / step, step)
            # A cubic with the angular speeds at both ends. Combining the three rotations
            # agrees with the ordinary Hermite curve whenever their axes coincide.
            leave, arrive = speeds[rows[i][0]][1], speeds[rows[i + 1][0]][0]
            change = mul(mul(advance(leave, da), advance(arc[here], b)), advance(arrive, db))
            own[here], value[here] = True, mul(turns[i][here], change)
    return own, {"thumb": rot(value, X), "fingers": rot(value, Y)}


def _shown(times, clock):
    """1 while a part follows its own keys, 0 where it is left to the clip. `times`: (seconds, 0 or 1) in order."""
    rows = [{"t": t, "own": [own]} for i, (t, own) in enumerate(times) if i == 0 or t > times[i - 1][0]]
    return np.clip(_follow(rows, clock, lambda key: key["own"])[:, 0], 0, 1)


def _keyed(keys, clock):
    """The keys with a place of their own, and how much the part follows them."""
    return [key for key in keys if key["in"] != "free"], _shown([(key["t"], float(key["in"] != "free")) for key in keys], clock)


# ---------------------------------------------------------------- feet
def _times(item):
    return (item["t"], item["t"]) if item["type"] == "air" else (item["from"], item["to"])


def _swing_height(way, times, places, at, ankle, hip, seconds, roots):
    """Adjust only the vertical tangent between a support and an explicit higher ankle key.

    A hip that keeps moving while the foot starts from rest can extend the leg
    past both keyed poses, then snap the knee back. Find the smallest lift that
    avoids that extra extension. The same construction backwards handles arrival.
    """
    for edge, other in ((0, 1), (-1, -2)):
        if "ground" not in way[edge] or "ground" in way[other]:
            continue
        start, end = times[edge], times[other]
        rise = places[other][1] - places[edge][1]
        if rise <= 0 or start == end:
            continue
        u = (at - start) / (end - start)
        here = (at > min(start, end) + 1e-6) & (at < max(start, end) - 1e-6)
        if not here.any():
            continue
        # Keep the horizontal path. The remaining reach on the vertical axis
        # bounds the ankle both below and above the hip.
        joints = np.stack([np.interp([start, end], seconds, axis) for axis in roots.T], axis=1)
        reach2 = np.sum((joints - [places[edge], places[other]]) ** 2, axis=1).max()
        x, y, z = (hip[here] - ankle[here]).T
        vertical = np.sqrt(np.maximum(reach2 - x * x - z * z, 0.0))
        # Hermite's start tangent contributes w times the speed times the duration.
        # The secant bounds that speed, preserving monotonic height between keys.
        w = u[here] * (1 - u[here]) ** 2
        needed = np.max((y - vertical) / w)
        safe = np.min((y + vertical) / w)
        ankle[here, 1] += w * max(0., min(rise, needed, safe))


def _foot(side, items, clock, root, rise, deep):
    """Ankle, turn of foot and toes, direction of the knee, and the height of the ground, from stands and
    free places. `root`: where the leg begins; `rise`: how far a jump has carried the body; `deep`: the lowest ground of all."""
    t, n = clock.times, len(clock.times)
    length = leg_length(side)
    # A foot may stand from one round of a loop into the next.
    seconds, roots = clock.around(t, lambda part, r: part + r * clock.seconds), clock.around(root, clock.ground)
    ankle, yaw, pitch, bent, done = np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    ground, known = np.zeros(n), np.zeros(n, bool)
    stops = []

    def planted(at, face, lift, hip):
        """Ankle and pitch of the foot on the ground; the heel comes up by itself when the leg would be too short."""
        at, face = np.broadcast_to(at, hip.shape), np.full(len(hip), face)
        lift = np.where(lift >= 0, heel_up(hip, at, face, lift, length), lift)
        return on_ground(at, face, lift), lift

    for k, r in clock.rounds(len(items)):
        item, (start, stop) = items[k], (moment + r * clock.seconds for moment in _times(items[k]))
        at, face = clock.ground(np.asarray(item["at"], float), r), item.get("yaw", 0.0) + r * clock.turn
        if item["type"] == "air":
            stops.append({"times": (start, stop), "at": at[1], "ankles": [at + Y * ANKLE] * 2, "yaw": face, "pitch": [item.get("pitch", 0.0)] * 2})
            continue
        toes, heel = item.get("roll", (0.0, 0.0))

        def lifted(when, start=start, stop=stop, item=item, toes=toes, heel=heel):
            down = (when - start) / max(min(0.2, (stop - start) / 3), 1e-3)
            off = np.clip((when - stop) / max(min(0.25, (stop - start) / 2), 1e-3) + 1, 0, 1)
            return item.get("heel", 0.0) - toes * (1 - curves.rise(down)) + heel * curves.rise(off)

        edges = []
        for moment in (start, stop):
            # Seen from the round in which the hips are known.
            lap = np.floor(moment / clock.seconds) if clock.loop else 0
            index = min(n - 1, max(0, frame_index(moment - lap * clock.seconds)))
            edges.append(planted(at, face, lifted(np.array([moment])), clock.ground(root[index:index + 1], int(lap))))
        stops.append({"times": (start, stop), "at": at[1], "ankles": [ankles[0] for ankles, _ in edges], "yaw": face, "ground": at[1],
                      "pitch": [float(p[0]) for _, p in edges]})
        long = (seconds >= start - 1e-6) & (seconds <= stop + 1e-6)
        here = clock.within(long)
        if here.any():
            stood, lift = np.zeros((len(seconds), 3)), np.zeros(len(seconds))
            stood[long], lift[long] = planted(at, face, lifted(seconds[long]), roots[long])
            ankle[here], pitch[here] = clock.within(stood)[here], clock.within(lift)[here]
            yaw[here], bent[here], ground[here], known[here] = face, np.maximum(pitch[here], 0), at[1], True
            done |= here

    planted_frames = done.copy()
    levels = [row["ground"] for row in stops if "ground" in row] or [0.0]
    # In the air: from where one stand ends, through the free places, to where the next one begins.
    k = 0
    while k < len(stops) - 1:
        last = k + 1
        while last < len(stops) - 1 and "ground" not in stops[last]:
            last += 1
        way = stops[k:last + 1]
        times = [way[0]["times"][1], *(row["times"][0] for row in way[1:])]
        here = (t > times[0] - 1e-6) & (t < times[-1] + 1e-6) & ~done
        if here.any():
            places, smooth = [row["ankles"][i == 0] for i, row in enumerate(way)], ["smooth"] * len(way)
            automatic = len(way) == 2 and all("ground" in row for row in way)
            at, hip = t[here], root[here]
            count = len(at)
            if not automatic and clock.loop and (times[0] < 0 or times[-1] > t[-1]):
                # Fit both sides of a loop seam to the same complete swing.
                extra = ((seconds < 0) | (seconds > t[-1])) & (seconds > times[0]) & (seconds < times[-1])
                at = np.concatenate([at, seconds[extra]])
                hip = np.concatenate([hip, roots[extra]])
            moved = _led(times, places, [row["yaw"] for row in way], smooth, at)
            if automatic:
                # Nothing is said about the way: over the ground by a share of its length, and up with a jump.
                u = (t[here] - times[0]) / (times[1] - times[0])
                far = np.linalg.norm((places[1] - places[0])[[0, 2]])
                moved[:, 1] += 16 * (u * (1 - u)) ** 2 * np.clip(0.03 + 0.12 * far, 0.04, 0.2) + rise[here] * 0.85
            else:
                _swing_height(way, times, places, at, moved, hip, seconds, roots)
            ankle[here] = moved[:count]
            yaw[here], pitch[here] = curves.through(times, [(row["yaw"], row["pitch"][i == 0]) for i, row in enumerate(way)], smooth, t[here]).T
            beside = [row["ground"] for row in way if "ground" in row]
            ground[here] = min(beside, default=0.0)
            known[here] = len(beside) == 2 and min(row["at"] for row in way) == min(beside)
            done |= here
        k = last
    for here, row, i in ((t <= stops[0]["times"][0] + 1e-6, stops[0], 0), (t >= stops[-1]["times"][1] - 1e-6, stops[-1], -1)):
        here = here & ~done
        ankle[here], yaw[here], pitch[here], ground[here], known[here] = row["ankles"][i], row["yaw"], row["pitch"][i], levels[i], "ground" in row
    # In the air the toes straighten, but not into the ground.
    ball = ankle[:, 1] + rot(turned(np.stack([pitch, yaw, 0 * yaw], -1)), BALL - Y * ANKLE)[:, 1]
    free = np.degrees(np.arcsin(np.clip((ball - ground - BALL[1]) / 0.08, 0, 1)))
    bent = np.maximum(bent, pitch - free)
    # Roll about the ball during support. In the air release the bend from its actual peak, not its blurred average.
    eased = clock.within(curves.soften(clock.around(bent, lambda part, _: part), 1.5, envelope=True))
    bent = np.where(planted_frames, bent, eased)
    turn = turned(np.stack([pitch, yaw, 0 * yaw], -1))
    out = _follow([{"t": _times(item)[0], "knee": [item.get("knee", 0.0)]} for item in items], clock, lambda key: key["knee"])[:, 0]
    # The pole is specified relative to the toes. Carry it from a leg pointing down to the actual hip-ankle axis.
    # Averaging foot and hip directions cancels them exactly halfway through a turn and flips the knee by 180°.
    pole = rot(about(Y, yaw + SIDES[side] * out), Z)
    knee = rot(between(-Y, ankle - root), pole)
    # A way that does not lead from stand to stand, or that goes lower than both, says nothing about what is under it.
    return ankle, turn, mul(turn, turned(np.stack([-bent, 0 * yaw, 0 * yaw], -1))), knee, np.where(known, ground, deep)


# ---------------------------------------------------------------- the clips a design starts from
def _side_joints(side):
    """The paired slots on the design skeleton in matching order, including the terminal joints."""
    return [*names_of(side).values(), f"ball_leaf_{side[0]}",
            *(f"{finger}_{joint}_{side[0]}" for finger in FINGERS for joint in ("01", "02", "03", "04_leaf"))]


OPPOSITE = {one: other for a, b in zip(_side_joints("left"), _side_joints("right"), strict=True) for one, other in ((a, b), (b, a))}


def _mirrored(motion):
    other = {"left": "right", "right": "left"}
    return Motion({OPPOSITE.get(name, name): turn * np.array([1.0, -1, -1, 1]) for name, turn in motion.turns.items()},
                  motion.hips * np.array([-1.0, 1, 1]), {other[side]: level for side, level in motion.ground.items()})


def _sampled(motion, frames, loops):
    """At a loop boundary the next cycle continues from the endpoint of the previous ground path."""
    last = motion.frames - 1
    if not last:
        return Motion({name: turn.repeat(len(frames), axis=0) for name, turn in motion.turns.items()},
                      motion.hips.repeat(len(frames), axis=0), {side: level.repeat(len(frames)) for side, level in motion.ground.items()})
    if loops:
        laps, at = np.divmod(frames, last)
    else:
        at = np.clip(frames, 0, last)
    low = np.minimum(at.astype(int), last - 1)
    part = at - low
    hips = motion.hips[low] * (1 - part)[:, None] + motion.hips[low + 1] * part[:, None]
    if loops:
        hips += laps[:, None] * (motion.hips[-1] - motion.hips[0]) * [1, 0, 1]
    levels = {side: level[low] * (1 - part) + level[low + 1] * part for side, level in motion.ground.items()}
    return Motion({name: mix(turn[low], turn[low + 1], part) for name, turn in motion.turns.items()}, hips, levels)


def _pace(motion):
    """How fast a clip that steps on the spot would go: against the way of its planted feet, (x, z) in m/s."""
    speeds = []
    toes = motion.places(("LeftToeBase", "RightToeBase"))
    for side in SIDES:
        joint = toes[names_of(side)["ToeBase"]]
        height = joint[:, 1] - motion.ground.get(side, 0)
        low = height < height.min() + 0.03
        speeds.extend((np.diff(joint[:, [0, 2]], axis=0) * FPS)[low[1:] & low[:-1]])
    return -np.median(np.array(speeds), axis=0) if speeds else np.zeros(2)


def _started_from(rows, clips, clock):
    """What the clips do, in the space of the path; how far their steps would carry the body over the ground, forward being z;
    and how far they do. While one clip goes over into the next, the steps of both count as much as their poses do."""
    # Insert clip and fade boundaries between output frames too. A cut inside
    # one frame preserves the part of the step on each side of that instant.
    frames, out = clock.times, None
    cuts = [edge for row in rows for edge in (row["at"], row["at"] + row.get("blend", 0.0))
            if frames[0] < edge < frames[-1]]
    t = np.unique(np.r_[frames, cuts]) if cuts else frames
    walked, carried = np.zeros((2, len(t) - 1, 3))
    for row in rows:
        source, loops = clips[row["clip"]]["motion"], clips[row["clip"]]["loop"]
        source = _mirrored(source) if row.get("mirror") else source
        speed = row.get("speed", 1.0)
        with np.errstate(over="ignore"):  # a faster-than-one-frame clip immediately reaches its last sample
            elapsed = np.clip((t - row["at"]) * speed, 0, row["to"] - row["from"])
        part = _sampled(source, (row["from"] + elapsed) * FPS, loops)
        way = np.diff(elapsed)[:, None] * _flat(_pace(source))
        if out is None:
            out, walked, carried = part, way, way * bool(row.get("travel"))
            continue
        blend = row.get("blend", 0.0)
        if blend:
            with np.errstate(over="ignore"):
                share = curves.rise((t - row["at"]) / blend)[:, None]
                mid = curves.rise(((t[1:] + t[:-1]) / 2 - row["at"]) / blend)[:, None]
            # Exact mean of the cubic fade over a linear step.
            between = (share[:-1] + 4 * mid + share[1:]) / 6
        else:
            share = (t >= row["at"]).astype(float)[:, None]
            between = share[:-1]
        # Source clips do not share a horizontal origin. Join their velocities without pulling a moving body back
        # towards the new clip's first position. Height, like the pose, is absolute.
        hips = out.hips * (1 - share) + part.hips * share
        step = np.diff(out.hips, axis=0) * (1 - between) + np.diff(part.hips, axis=0) * between
        hips[:, [0, 2]] = (out.hips[0] + _added(step))[:, [0, 2]]
        levels = {side: out.ground.get(side, 0) * (1 - share[:, 0]) + part.ground.get(side, 0) * share[:, 0] for side in SIDES}
        out = Motion({name: mix(out.turn(name), part.turn(name), share) for name in out.turns.keys() | part.turns.keys()}, hips, levels)
        walked = walked * (1 - between) + way * between
        carried = carried * (1 - between) + way * between * bool(row.get("travel"))
    if len(t) == len(frames):
        return out, _added(walked), _added(carried)
    keep = np.searchsorted(t, frames)
    out = Motion({name: turn[keep] for name, turn in out.turns.items()}, out.hips[keep],
                 {side: level[keep] for side, level in out.ground.items()})
    return out, _added(walked)[keep], _added(carried)[keep]


def _added(steps):
    """Where the steps from frame to frame lead, from nothing."""
    return np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])


def _steps(ball, airborne=None, *, level=0):
    """(first, last) frame of every stretch in which the ball of a foot stands still on the ground of its clip."""
    if len(ball) < 3:  # No interval with a central velocity sample.
        return []
    speed = np.linalg.norm(np.gradient(ball[:, [0, 2]], axis=0), axis=1) * FPS
    height = ball[:, 1] - level
    down = (height < height.min() + 0.03) & (speed < 0.4)
    if airborne is not None:
        down &= ~airborne
    edges = np.flatnonzero(np.diff(np.r_[0, down.astype(int), 0]))
    return [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a > 2]


def _slide(ball, place, yaw, stands):
    """How fast the ball of a foot moves over the ground during its stands, while the body moves over it as well."""
    if not stands:
        return np.zeros(len(ball))
    speed, out = np.r_[0, np.linalg.norm(np.diff(ball[:, [0, 2]], axis=0), axis=1)] * FPS, np.zeros(len(ball))
    speed *= (np.linalg.norm(np.gradient(place, axis=0), axis=1) * FPS > 0.05) | (np.abs(np.gradient(yaw)) * FPS > 20)
    for a, b in stands:
        out[a + 1:b + 1] = speed[a + 1:b + 1]
    return out


def _held(clock, ankle, foot, yaw, steps, toe):
    """A clip's own steps on a path that bends or that the clip was not made for: a foot that stands stays where it is in
    the middle of its step, and on the way to the next one the difference fades from the one to the other."""
    count = len(ankle) - 1
    ball = ankle + rot(foot, toe)
    balls, yaws = clock.around(ball, clock.ground), clock.around(yaw, lambda part, r: part + r * clock.turn)
    stands = []
    for a, b in ((a + i * count, b + i * count) for i in range(3 if clock.loop else 1) for a, b in steps):
        if stands and a <= stands[-1][1] + 1:  # at the end of a round and on at the beginning of the next
            stands[-1][1] = b
        else:
            stands.append([a, b])
    move, spin = np.zeros((len(balls), 3)), np.zeros(len(balls))
    last = None
    for a, b in stands:
        middle = (a + b) // 2
        still = slice(a, b + 1)
        move[still], spin[still] = (balls[middle] - balls[still]) * np.array([1.0, 0, 1.0]), yaws[middle] - yaws[still]
        if last is None:
            move[:a], spin[:a] = move[a], spin[a]
        else:
            u = curves.rise(np.arange(1, a - last) / (a - last))
            move[last + 1:a] = move[last] + (move[a] - move[last]) * u[:, None]
            spin[last + 1:a] = spin[last] + (spin[a] - spin[last]) * u
        last = b
    if last is None:
        return ankle, foot
    move[last + 1:], spin[last + 1:] = move[last], spin[last]
    move, spin = clock.within(move), clock.within(spin)
    foot = mul(about(Y, spin), foot)
    return ball + move - rot(foot, toe), foot


# ---------------------------------------------------------------- the trunk
def _heights(keys, jumps, clock, base):
    """A flight constrains the actual hip height, including a clip's own up and down. The body carries its unkeyed feet
    with the change from the clip; feet with their own steps see the arc above the straight line between both contacts."""
    t = clock.times
    keys = [key for key in keys if not any(jump["from"] < key["t"] < jump["to"] for jump in jumps)]
    edges = np.array([[jump["from"], jump["to"]] for jump in jumps])
    levels = (_follow(keys, clock, lambda key: key["move"][1:2], edges.ravel()).reshape(-1, 2)
              if keys else np.zeros_like(edges))
    rows = {at: (key["move"][1], key.get("ease", "smooth")) for key, _, at in _in_time(keys, clock)}
    arrivals, departures = {}, {}
    for (a, b), (low, high) in zip(edges, levels):
        before, first, last, after = np.interp([a - 1 / FPS, a, b, b + 1 / FPS], t, base)
        speed = (high + last - low - first) / (b - a)
        for _, r in clock.rounds(1):
            start, end = a + r * clock.seconds, b + r * clock.seconds
            rows.setdefault(start, (low, "smooth"))
            rows.setdefault(end, (high, "smooth"))
            arrivals[start] = speed + GRAVITY * (b - a) / 2 - (first - before) * FPS
            departures[end] = speed - GRAVITY * (b - a) / 2 - (after - last) * FPS
    times = sorted(rows)
    values = np.array([[rows[at][0]] for at in times])
    into, out = curves.slopes(times, values, [rows[at][1] for at in times])
    # Match the flight velocity on the ground only as far as the neighbouring heights allow. Unbounded tangents could
    # pull the hips through the ground even between identical keys. The monotone Hermite bound is 3 times the secant.
    slopes = np.diff(values[:, 0]) / np.diff(times)
    for i, at in enumerate(times):
        if rows[at][1] != "smooth":
            continue
        if at in arrivals and i > 0:
            slope = slopes[i - 1]
            into[i] = np.clip(arrivals[at], min(0, 3 * slope), max(0, 3 * slope))
        if at in departures and i < len(slopes):
            slope = slopes[i]
            out[i] = np.clip(departures[at], min(0, 3 * slope), max(0, 3 * slope))
    move = curves.through(times, values, None, t, into=into, out=out)[:, 0]
    rise, carry = np.zeros((2, len(t)))
    for (a, b), level in zip(edges, levels):
        here = (t > a) & (t < b)
        first, last = np.interp([a, b], t, base)
        rise[here] = GRAVITY * (t[here] - a) * (b - t[here]) / 2
        carry[here] = np.interp(t[here], [a, b], [first, last]) + rise[here] - base[here]
        move[here] = np.interp(t[here], [a, b], level) + carry[here]
    return move, rise, carry


def _spread(names, wanted, turns, shares):
    """Turns a chain of joints so that its last one gets the wanted turn, each joint its share of the way."""
    extra = mul(wanted, inv(turns[names[-1]]))
    turns.update({name: mul(mix(np.broadcast_to(ID, extra.shape), extra, np.full(len(extra), share)), turns[name])
                  for name, share in zip(names, shares)})


def _spaces(turns, hips_at, place, face):
    body = Motion(turns, hips_at)
    at = body.places(tuple(JOINT.values()))
    return {"path": _space(place, face), **{
        name: _space(at[joint] + rot(body.turn(joint), ORIGIN[name] - PLACE[joint]), body.turn(joint)) for name, joint in JOINT.items()}}


def waits(design) -> dict[str, set[str]]:
    """For the look and each hand those of the others it has to come after, also through one another, because its keys lie in
    their space. The space of the head is ready when the look is; the look itself counts from the head as it was before."""
    out = {part: {"gaze" if key["in"] == "head" else key["in"] for key in design.get(part) or []} & set(LAST) - {part} for part in LAST}
    for _ in LAST:
        out = {part: first.union(*(out[other] for other in first)) for part, first in out.items()}
    return out


def _looking(chest, seen):
    """The head turned towards a direction, as far as a neck goes."""
    local = rot(inv(chest), unit(seen))
    yaw = np.clip(np.degrees(np.arctan2(local[:, 0], local[:, 2])), -75, 75)
    down = np.clip(-np.degrees(np.arcsin(np.clip(local[:, 1], -1, 1))), -50, 60)
    return mul(chest, turned(np.stack([down, yaw, 0 * yaw], -1)))


# ---------------------------------------------------------------- the whole body
def solve(design: dict, clips: dict[str, dict] | None = None) -> Solved:
    """`clips`: id to {"motion", "loop"} of the clips the design starts from."""
    keys = design.get("path") or [{"t": 0.0, "at": [0, 0], "face": 0}]
    clock = _Clock(float(design["seconds"]), design["loop"], _flat(keys[0]["at"]), _flat(keys[-1]["at"]), keys[-1]["face"] - keys[0]["face"])
    t = clock.times
    n = len(t)
    place, yaw = _path(keys, clock)
    clip, stepped, carried = _started_from(design["clips"], clips or {}, clock) if design.get("clips") else (None, *np.zeros((2, n, 3)))
    # Every step of a clip goes where the body faces at that moment.
    way = _added(rot(about(Y, (yaw[1:] + yaw[:-1]) / 2), np.diff(carried, axis=0)))
    place, clock = place + way, replace(clock, end=clock.end + way[-1])
    face = about(Y, yaw)
    base = clip or Motion({name: np.tile(turn, (n, 1)) for name, turn in standing().turns.items()}, np.tile(standing().hips, (n, 1)))

    # Trunk and head. A part with keys has its own direction, whatever the part below it does; one without goes along.
    hips, turns = design.get("hips"), {}
    move = _follow(hips, clock, lambda key: key["move"]) if hips else np.zeros((n, 3))
    rise, carry = np.zeros((2, n))
    if design.get("jumps"):
        move[:, 1], rise, carry = _heights(hips or [], design["jumps"], clock, base.hips[:, 1])
    airborne = rise > 0

    def leaning(name):
        keys = design.get(name)
        return turned(_follow(keys, clock, lambda key: key["turn"])) if keys else None

    def along(name, lower):
        return mul(turns[lower], mul(inv(base.turn(lower)), base.turn(name)))

    own = leaning("hips")
    turns["Hips"] = mul(face, base.turn("Hips") if own is None else mul(own, base.turn("Hips")))
    hips_at = place + rot(face, base.hips + move)
    turns.update({name: along(name, "Hips") for name in TRUNK})
    chest = leaning("chest")
    if chest is not None:
        _spread(TRUNK, mul(face, mul(chest, base.turn("Spine2"))), turns, (0.3, 0.65, 1.0))
    turns.update({name: along(name, "Spine2") for name in ("Neck", "Head")})
    head, gaze = leaning("head"), design.get("gaze") or []
    if head is not None:
        _spread(("Neck", "Head"), mul(face, mul(head, base.turn("Head"))), turns, (0.45, 1.0))
    solved = Solved(Motion(turns, hips_at), t, place, place - place[0] if design.get("inPlace") else np.zeros((n, 3)))

    # Legs. Without keys the feet stay where the clip or the standing body has them, however the hips move.
    feet = base.places(("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"))
    deep = min([0.0, *(item["at"][1] for side in SIDES for item in design.get(f"{side}Foot") or [] if item["type"] == "stand")])
    for side in SIDES:
        names, plan = names_of(side), design.get(f"{side}Foot") or []
        items = [item for item in plan if item["type"] != "free"]
        foot, toe = mul(face, base.turn(names["Foot"])), mul(face, base.turn(names["ToeBase"]))
        ankle = place + rot(face, feet[names["Foot"]])
        level = base.ground.get(side, np.zeros(n))
        if clip:
            stands = _steps(feet[names["ToeBase"]] + carried, airborne, level=level)
            ankle, held = _held(clock, ankle, foot, yaw, stands, STEP[names["ToeBase"]])
            foot, toe = held, mul(mul(held, inv(foot)), toe)
        ankle[:, 1] += carry
        root = hips_at + rot(turns["Hips"], STEP[names["UpperLeg"]])
        ahead = rot(face, knee_way(base, side)) if clip else rot(between(-Y, ankle - root), rot(face, Z))
        kept, solved.ground[side] = np.ones(n), level
        if items:
            own_ankle, own_foot, own_toe, knee, ground = _foot(side, items, clock, root, rise, deep)
            w = _shown([(moment, float(item["type"] != "free")) for item in plan for moment in _times(item)], clock)
            ankle, foot, toe = ankle + (own_ankle - ankle) * w[:, None], mix(foot, own_foot, w), mix(toe, own_toe, w)
            ahead, kept, solved.ground[side] = ahead * (1 - w)[:, None] + knee * w[:, None], 1 - w, level * (1 - w) + ground * w
            solved.planted[side] = [(item["from"], item["to"]) for item in items if item["type"] == "stand"]
        limb, solved.short[f"{side}Foot"] = leg(
            side, turns["Hips"], hips_at, ankle, foot, toe, ahead,
            (*(mul(face, base.turn(names[part])) for part in ("UpperLeg", "LowerLeg")), kept) if clip else None)
        turns.update(limb)
        if not items:
            # Where the leg really puts the foot: one that is too short for its step drags it along.
            ball = Motion(turns, hips_at).places((names["ToeBase"],))[names["ToeBase"]]
            solved.slide[side] = _slide(ball, place, yaw, _steps(feet[names["ToeBase"]] + stepped, airborne, level=level))

    # The look and the arms, each after those in whose space its keys lie.
    chest_at = Motion(turns, hips_at).places(("Spine2",))["Spine2"]
    around, first = _spaces(turns, hips_at, place, face), waits(design)
    for part in sorted(LAST, key=lambda part: len(first[part])):
        if part == "gaze":
            if any(key["in"] != "free" for key in gaze):
                looks, shown = _keyed(gaze, clock)
                wanted = _looking(turns["Spine2"], _reach(looks, clock, around, lambda k: ("point", looks[k]["in"], looks[k]["at"])) - around["head"].origin)
                _spread(("Neck", "Head"), mix(turns["Head"], wanted if head is None else mul(wanted, head), shown), turns, (0.45, 1.0))
                around.update(_spaces(turns, hips_at, place, face))
            continue
        side = part.removesuffix("Hand")
        names, plan = names_of(side), design.get(f"{side}Hand") or []
        keys, w = _keyed(plan, clock) if plan else ([], None)
        joints = [f"{finger}_{i:02d}_{side[0]}" for finger in FINGERS for i in (1, 2, 3)]
        hand = names["Hand"]
        held = {name: mul(inv(base.turn(hand)), base.turn(name)) for name in joints}
        turns.update({names[part]: along(names[part], "Spine2") for part in ("Shoulder", "UpperArm", "LowerArm", "Hand")})
        if keys:
            fixed, palm = _palm(keys, clock, around, side)

            def toward(name, keys=keys):
                """The keys' own direction where they give one, the natural one of the arm where they do not."""
                if not any(name in key for key in keys):
                    return lambda natural: natural
                if fixed is not None and fixed.all():
                    return lambda natural: palm[name]

                def guided(natural):
                    free = _reach(
                        keys, clock, around, lambda k: ("way", keys[k]["in"], unit(keys[k][name])) if name in keys[k] else natural,
                        swing=(np.zeros((n, 3)), rot(turns["Spine2"], Z)))
                    return free if fixed is None else np.where(fixed[:, None], palm[name], free)

                return guided

            shoulder = chest_at + rot(turns["Spine2"], STEP[names["Shoulder"]] + STEP[names["UpperArm"]])
            front = rot(turns["Spine2"], unit(np.array([0.3 * SIDES[side], -0.4, 1.0])))
            grip = _reach(keys, clock, around, lambda k: ("point", keys[k]["in"], keys[k]["at"]), swing=(shoulder, front))
            swivel = _follow(keys, clock, lambda key: [key.get("elbow", 0.0)])[:, 0]
            limb, short, off = arm(side, turns["Spine2"], chest_at, grip, swivel, toward("thumb"), toward("fingers"))
            solved.short[part], solved.off[side] = short * w, off * w
            turns.update({name: mix(turns[name], turn, w) for name, turn in limb.items()})
            closing = [key for key in keys if "curl" in key]
            if closing:
                curls = _follow(closing, clock, lambda key: key["curl"] if isinstance(key["curl"], list) else [key["curl"]] * 5)
                held = {name: mix(held[name], turn, w) for name, turn in curled(side, curls).items()}
        turns.update({name: mul(turns[hand], turn) for name, turn in held.items()})
        solved.hands[side] = middle, axes = closed_hand(Motion(turns, hips_at), side)
        around[part] = _Space(middle, axes)

    solved.motion.hips = hips_at - solved.shift
    return solved
