"""From a design to a motion: every body part follows its own keys, the limbs reach for their targets, planted feet stay
where they are, and what a design leaves out is done by the clip it starts from or by a relaxed standing body."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import curves
from .limbs import ANKLE, BALL, FINGERS, SIDES, arm, curled, heel_up, knee_way, leg, leg_length, names_of, on_ground, standing
from .rig import FPS, ID, PLACE, STEP, X, Y, Z, Motion, about, inv, mix, mul, rot, turned, unit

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
    # Per frame: metres a limb is too short for its target, and degrees a hand stays off its direction.
    short: dict[str, np.ndarray] = field(default_factory=dict)
    off: dict[str, np.ndarray] = field(default_factory=dict)
    # Per foot without keys: metres per second it slides over the ground while it stands, 0 in the air.
    slide: dict[str, np.ndarray] = field(default_factory=dict)
    # Per foot: the height of the ground under it as its stands have it, 0 where nothing is planned.
    ground: dict[str, np.ndarray] = field(default_factory=dict)
    # Per hand: the middle of the closed hand and (frames, 3, 3) with its palm, thumb and finger directions in rows.
    hands: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def closed_hand(motion: Motion, side: str) -> tuple[np.ndarray, np.ndarray]:
    """The middle of the closed hand per frame, and its palm, thumb and finger directions in rows."""
    hand = names_of(side)["Hand"]
    turn = motion.turn(hand)
    axes = np.stack([rot(turn, -Y), rot(turn, Z), rot(turn, X * SIDES[side])], axis=1)
    return motion.places((hand,))[hand] + np.einsum("j,fji->fi", np.array([0.03, 0, 0.085]), axes), axes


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
        return np.arange(round(self.seconds * FPS) + 1) / FPS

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


def _follow(keys, clock, value):
    """The curve through `value(key)` of all keys."""
    rows = _in_time(keys, clock)
    return curves.through([at for *_, at in rows], [value(key) for key, *_ in rows], [key.get("ease", "smooth") for key, *_ in rows], clock.times)


def _passed(times, points, eases, i, axes):
    """(incoming, outgoing) speed in key i along `axes`, the directions of its own space in rows. Seen from there, a design
    that is turned as a whole gives the same motion, turned."""
    window = [j for j in (i - 1, i, i + 1) if 0 <= j < len(times)]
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
        at, still = min(last, round(keys[k]["t"] * FPS)), of[k][1] == "world"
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


def _foot(side, items, clock, root, rise, deep):
    """Ankle, turn of foot and toes, how many degrees the knee points outward, and the height of the ground, from stands and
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
            return item.get("heel", 0.0) - toes * (1 - curves.rise(down)) + heel * off ** 2

        edges = []
        for moment in (start, stop):
            # Seen from the round in which the hips are known.
            lap = np.floor(moment / clock.seconds) if clock.loop else 0
            index = min(n - 1, max(0, round((moment - lap * clock.seconds) * FPS)))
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
            moved = _led(times, places, [row["yaw"] for row in way], smooth, t[here])
            if len(way) == 2:
                # Nothing is said about the way: over the ground by a share of its length, and up with a jump.
                u = (t[here] - times[0]) / (times[1] - times[0])
                far = np.linalg.norm((places[1] - places[0])[[0, 2]])
                moved[:, 1] += 16 * (u * (1 - u)) ** 2 * np.clip(0.03 + 0.12 * far, 0.04, 0.2) + rise[here] * 0.85
            ankle[here] = moved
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
    bent = np.maximum(clock.within(curves.soften(clock.around(bent, lambda part, _: part), 1.5)), pitch - free)
    turn = turned(np.stack([pitch, yaw, 0 * yaw], -1))
    out = _follow([{"t": _times(item)[0], "knee": [item.get("knee", 0.0)]} for item in items], clock, lambda key: key["knee"])[:, 0]
    # A way that does not lead from stand to stand, or that goes lower than both, says nothing about what is under it.
    return ankle, turn, mul(turn, turned(np.stack([-bent, 0 * yaw, 0 * yaw], -1))), out, np.where(known, ground, deep)


# ---------------------------------------------------------------- the clips a design starts from
def _mirrored(motion):
    def other(name):
        if name.endswith(("_l", "_r")):
            return name[:-1] + ("r" if name[-1] == "l" else "l")
        return name.replace("Left", "Right") if "Left" in name else name.replace("Right", "Left")

    return Motion({other(name): turn * np.array([1.0, -1, -1, 1]) for name, turn in motion.turns.items()}, motion.hips * np.array([-1.0, 1, 1]))


def _sampled(motion, frames, loops):
    """A motion at fractional frames. One that loops begins again after its end."""
    last = motion.frames - 1
    at = np.mod(frames, last) if loops else np.clip(frames, 0, last)
    low = np.minimum(at.astype(int), last - 1)
    part = at - low
    return Motion({name: mix(turn[low], turn[low + 1], part) for name, turn in motion.turns.items()},
                  motion.hips[low] * (1 - part)[:, None] + motion.hips[low + 1] * part[:, None])


def _pace(motion):
    """How fast a clip that steps on the spot would go: against the way of its planted feet, (x, z) in m/s."""
    speeds = []
    for joint in motion.places(("LeftToeBase", "RightToeBase")).values():
        low = joint[:, 1] < joint[:, 1].min() + 0.03
        speeds.extend((np.diff(joint[:, [0, 2]], axis=0) * FPS)[low[1:] & low[:-1]])
    return -np.median(np.array(speeds), axis=0) if speeds else np.zeros(2)


def _started_from(rows, clips, clock):
    """What the clips do, in the space of the path; how far their steps would carry the body over the ground, forward being z;
    and how far they do. While one clip goes over into the next, the steps of both count as much as their poses do."""
    t, out = clock.times, None
    walked, carried = np.zeros((2, len(t) - 1, 3))
    for row in rows:
        source, loops = clips[row["clip"]]["motion"], clips[row["clip"]]["loop"]
        source = _mirrored(source) if row.get("mirror") else source
        speed = row.get("speed", 1.0)
        since = np.clip(t - row["at"], 0, (row["to"] - row["from"]) / speed)
        part = _sampled(source, (row["from"] + since * speed) * FPS, loops)
        way = np.diff(since)[:, None] * _flat(_pace(source) * speed)
        if out is None:
            out, walked, carried = part, way, way * bool(row.get("travel"))
            continue
        share, between = (curves.rise((at - row["at"]) / max(row.get("blend", 0.0), 1e-6))[:, None] for at in (t, (t[1:] + t[:-1]) / 2))
        out = Motion({name: mix(out.turns[name], turn, share) for name, turn in part.turns.items()}, out.hips * (1 - share) + part.hips * share)
        walked = walked * (1 - between) + way * between
        carried = carried * (1 - between) + way * between * bool(row.get("travel"))
    return out, _added(walked), _added(carried)


def _added(steps):
    """Where the steps from frame to frame lead, from nothing."""
    return np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])


def _steps(ball):
    """(first, last) frame of every stretch in which the ball of a foot stands still on the ground of its clip."""
    speed = np.linalg.norm(np.gradient(ball[:, [0, 2]], axis=0), axis=1) * FPS
    down = (ball[:, 1] < ball[:, 1].min() + 0.03) & (speed < 0.4)
    edges = np.flatnonzero(np.diff(np.r_[0, down.astype(int), 0]))
    return [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a > 2]


def _slide(ball, place, yaw, stands):
    """How fast the ball of a foot moves over the ground during its stands, while the body moves over it as well."""
    speed, out = np.r_[0, np.linalg.norm(np.diff(ball[:, [0, 2]], axis=0), axis=1)] * FPS, np.zeros(len(ball))
    speed *= (np.linalg.norm(np.gradient(place, axis=0), axis=1) * FPS > 0.05) | (np.abs(np.gradient(yaw)) * FPS > 20)
    for a, b in stands:
        out[a + 1:b + 1] = speed[a + 1:b + 1]
    return out


def _held(clock, ankle, foot, yaw, steps):
    """A clip's own steps on a path that bends or that the clip was not made for: a foot that stands stays where it is in
    the middle of its step, and on the way to the next one the difference fades from the one to the other."""
    toe, count = STEP["LeftToeBase"], len(ankle) - 1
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
def _heights(keys, jumps, clock):
    """The height of the hips, and how far a jump has carried them. Between `from` and `to` of a jump they fly; the keys
    before and after lead into the flight and catch it."""
    keys, t = keys or [{"t": 0.0, "move": [0, 0, 0]}], clock.times
    plain = _follow(keys, clock, lambda key: key["move"][1:2])[:, 0]
    if not jumps:
        return plain, 0 * t
    rows, rise = {}, 0 * t
    for k, r in clock.rounds(len(keys)):
        if not any(jump["from"] < keys[k]["t"] < jump["to"] for jump in jumps):
            rows[keys[k]["t"] + r * clock.seconds] = keys[k]["move"][1], keys[k].get("ease", "smooth"), None
    for jump in jumps:
        long = jump["to"] - jump["from"]
        low, high = np.interp([jump["from"], jump["to"]], t, plain)
        up = (high - low) / long + GRAVITY * long / 2
        for _, r in clock.rounds(1):
            rows[jump["from"] + r * clock.seconds] = low, "smooth", up
            rows[jump["to"] + r * clock.seconds] = high, "smooth", up - GRAVITY * long
        u = np.clip((t - jump["from"]) / long, 0, 1)
        rise += GRAVITY * long ** 2 / 2 * u * (1 - u)
    times = sorted(rows)
    values = np.array([[rows[at][0]] for at in times])
    into, out = curves.slopes(times, values, [rows[at][1] for at in times])
    for i, at in enumerate(times):
        if rows[at][2] is not None:
            into[i] = out[i] = rows[at][2]
    return curves.through(times, values, None, t, into=into, out=out)[:, 0], rise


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
    move[:, 1], rise = _heights(hips, design.get("jumps") or [], clock)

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
    for side, s in SIDES.items():
        names, plan = names_of(side), design.get(f"{side}Foot") or []
        items = [item for item in plan if item["type"] != "free"]
        foot, toe = mul(face, base.turn(names["Foot"])), mul(face, base.turn(names["ToeBase"]))
        ankle = place + rot(face, feet[names["Foot"]])
        if clip:
            ankle, held = _held(clock, ankle, foot, yaw, _steps(feet[names["ToeBase"]] + carried))
            foot, toe = held, mul(mul(held, inv(foot)), toe)
        ahead = unit(rot(face, knee_way(base, side)) if clip else rot(face, Z) + rot(turns["Hips"], Z))
        kept, solved.ground[side] = np.ones(n), np.zeros(n)
        if items:
            root = hips_at + rot(turns["Hips"], STEP[names["UpperLeg"]])
            own_ankle, own_foot, own_toe, out, ground = _foot(side, items, clock, root, rise, deep)
            outward = rot(turned(np.stack([0 * t, s * out, 0 * t], -1)), Z)
            level = rot(own_foot, Z) * np.array([1.0, 0, 1.0])
            knee = unit(rot(turned(np.stack([0 * t, np.degrees(np.arctan2(level[:, 0], level[:, 2])), 0 * t], -1)), outward) + rot(turns["Hips"], outward))
            w = _shown([(moment, float(item["type"] != "free")) for item in plan for moment in _times(item)], clock)
            ankle, foot, toe = ankle + (own_ankle - ankle) * w[:, None], mix(foot, own_foot, w), mix(toe, own_toe, w)
            ahead, kept, solved.ground[side] = ahead * (1 - w)[:, None] + knee * w[:, None], 1 - w, ground * w
            solved.planted[side] = [(item["from"], item["to"]) for item in items if item["type"] == "stand"]
        limb, solved.short[f"{side}Foot"] = leg(
            side, turns["Hips"], hips_at, ankle, foot, toe, ahead,
            (*(mul(face, base.turn(names[part])) for part in ("UpperLeg", "LowerLeg")), kept) if clip else None)
        turns.update(limb)
        if not items:
            # Where the leg really puts the foot: one that is too short for its step drags it along.
            ball = Motion(turns, hips_at).places((names["ToeBase"],))[names["ToeBase"]]
            solved.slide[side] = _slide(ball, place, yaw, _steps(feet[names["ToeBase"]] + stepped) if clip else [(0, n - 1)])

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
            def toward(name, keys=keys):
                """The keys' own direction where they give one, the natural one of the arm where they do not."""
                if not any(name in key for key in keys):
                    return lambda natural: natural
                return lambda natural: _reach(
                    keys, clock, around, lambda k: ("way", keys[k]["in"], unit(keys[k][name])) if name in keys[k] else natural,
                    swing=(np.zeros((n, 3)), rot(turns["Spine2"], Z)))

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
