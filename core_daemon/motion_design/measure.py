"""What is wrong with a solved motion, measured: the design's own promises, the limits of a body, and its weight.

Nothing here knows what the motion shows, so what a body does is only said: a limit is what the library's recorded clips stay within, with some room, and a design may
go beyond it on purpose. What the design itself asks for and does not get fails."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..i18n import tr
from .limbs import SIDES, names_of
from .rig import FPS, PARENT, PLACE, STEP, Motion, X, Y, Z, about, angle, between_degrees, dot, inv, mul, rot, unit

SHORT = 0.03  # metres a limb may miss its place
OFF = 20.0  # degrees a hand may miss its direction
FAST = 3800.0  # degrees per second
SNAP = 2000.0  # degrees per second a joint may gain or lose from one frame to the next
UNDER = 0.03  # metres under the ground
INSIDE = 0.045  # metres an arm may sink into the body
LEAN = 0.10  # metres the weight may lie outside the feet
STILL = 0.35  # metres per second, below which a body has to be balanced
SHARES = (("Hips", 0.14), ("Spine1", 0.14), ("Spine2", 0.22), ("Head", 0.08), ("LowerArm", 0.05), ("LowerLeg", 0.09), ("UpperLeg", 0.07))


@dataclass
class Finding:
    part: str
    begin: float
    end: float
    what: str
    fails: bool = True
    joins: tuple[float, ...] = ()

    def __str__(self):
        when = f"{self.begin:.2f} s" if self.end - self.begin < 1.5 / FPS else f"{self.begin:.2f}–{self.end:.2f} s"
        return f"{self.part} {when}: {self.what}"

    def out(self):
        return {"layerId": self.part, "part": self.part, "from": round(float(self.begin), 2), "to": round(float(self.end), 2),
                "what": str(self), "fails": self.fails, **({"joins": list(self.joins)} if self.joins else {})}


def _runs(wrong, least=1):
    """(first, last) frame of every stretch of a series that is true."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(wrong, int), 0]))
    return [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]


def _report(out, part, values, limit, say, least=1, fails=False):
    """One finding for the worst stretch in which `values` lie over the limit; how many more there are is said too."""
    runs = _runs(values > limit, least)
    if not runs:
        return
    a, b = max(runs, key=lambda run: values[run[0]:run[1] + 1].max())
    more = "" if len(runs) == 1 else tr("（另有 {n} 段）", n=len(runs) - 1)
    out.append(Finding(part, a / FPS, b / FPS, say(float(values[a:b + 1].max())) + more, fails))


# ---------------------------------------------------------------- the measures
def _joints(motion: Motion) -> dict[str, tuple[np.ndarray, float, str]]:
    """Degrees of the joints that go furthest, each with its limit and how it is called."""
    rows = {}
    chest, hips = motion.turn("Spine2"), motion.turn("Hips")
    across = rot(mul(inv(hips), chest), X)
    rows["chest"] = (np.abs(np.degrees(np.arctan2(-across[:, 2], across[:, 0]))), 70, tr("胸对胯扭转"))
    rows["head"] = (angle(mul(inv(chest), motion.turn("Head")), np.array([0, 0, 0, 1.0])), 95, tr("头对胸转动"))
    for side, s in SIDES.items():
        names = names_of(side)
        thigh = rot(mul(inv(hips), motion.turn(names["UpperLeg"])), unit(STEP[names["LowerLeg"]]))
        rows[f"{side}Foot back"] = (np.where(thigh[:, 2] < 0, np.degrees(np.arctan2(-thigh[:, 2], np.maximum(-thigh[:, 1], 1e-6))), 0), 50, tr("大腿向后"))
        rows[f"{side}Foot in"] = (np.degrees(np.arcsin(np.clip(-s * thigh[:, 0], -1, 1))), 40, tr("大腿向内交叉"))
        shin = rot(motion.turn(names["LowerLeg"]), unit(STEP[names["Foot"]]))
        knee = between_degrees(rot(motion.turn(names["UpperLeg"]), unit(STEP[names["LowerLeg"]])), shin)
        rows[f"{side}Foot knee"] = (knee, 155, tr("膝盖弯曲"))
        toes = rot(motion.turn(names["Foot"]), Z)
        rows[f"{side}Foot up"] = (between_degrees(shin, toes) - 90, 70, tr("脚背向小腿抬起"))
        rows[f"{side}Foot turn"] = (np.abs(np.degrees(np.arcsin(np.clip(dot(rot(motion.turn(names["LowerLeg"]), X), unit(toes - shin * dot(toes, shin)))[:, 0], -1, 1)))),
                                    60, tr("脚对小腿扭转"))
        above = rot(mul(inv(chest), motion.turn(names["UpperArm"])), unit(STEP[names["LowerArm"]]))
        rows[f"{side}Hand behind"] = (np.where(above[:, 1] > -0.2, np.degrees(np.arcsin(np.clip(-above[:, 2], -1, 1))), 0), 60, tr("上臂抬高时向后"))
    return rows


def _capsule_gap(a, b, c, d):
    """Distance between two segments per frame, sampled along both."""
    u = np.linspace(0, 1, 9)
    one = a[:, None] + (b - a)[:, None] * u[None, :, None]
    two = c[:, None] + (d - c)[:, None] * u[None, :, None]
    return np.linalg.norm(one[:, :, None] - two[:, None], axis=-1).min(axis=(1, 2))


def _through(motion, at):
    """How deep the forearms are inside the trunk, the head and each other."""
    hips, chest = motion.turn("Hips"), motion.turn("Spine2")
    # Two rods from hip to shoulder make a trunk wider than deep.
    trunk = [(at["Hips"] + rot(hips, np.array([x, 0.05, 0.03])), at["Spine2"] + rot(chest, np.array([x, 0.08, 0.02]))) for x in (-0.06, 0.06)]
    skull = at["Head"] + rot(motion.turn("Head"), np.array([0, 0.09, 0.01]))
    out = {}
    for side in SIDES:
        names = names_of(side)
        elbow, wrist = at[names["LowerArm"]], at[names["Hand"]]
        # The part next to the elbow lies against the body in many poses.
        begin = elbow + (wrist - elbow) * 0.35
        end = wrist + rot(motion.turn(names["Hand"]), STEP[f"middle_01_{side[0]}"]) * 0.6
        gaps = [0.10 + 0.032 - _capsule_gap(begin, end, a, b) for a, b in trunk]
        gaps.append(0.09 + 0.032 - _capsule_gap(begin, end, skull - Y * 0.01, skull + Y * 0.01))
        out[side] = np.max(gaps, axis=0)
    return out


def _soles(motion, at, ground):
    """How high the lowest point of each foot is over the ground under it."""
    low = {}
    for side in SIDES:
        names = names_of(side)
        foot = motion.turn(names["Foot"])
        points = [at[names["Foot"]] + rot(foot, np.array([0, -0.10, -0.045])), at[names["ToeBase"]] - Y * 0.015,
                  at[f"ball_leaf_{side[0]}"] - Y * 0.012]
        low[side] = np.min([p[:, 1] for p in points], axis=0) - ground[side]
    return low


def weight(motion: Motion, at) -> np.ndarray:
    """The centre of mass, from the shares of the body's parts."""
    total, out = 0.0, 0
    for joint, share in SHARES:
        for name in ([joint] if joint in at else [f"Left{joint}", f"Right{joint}"]):
            out, total = out + at[name] * share, total + share
    return out / total


def _outside(point, corners):
    """Metres a point on the ground lies outside the hull of the corners; 0 inside."""
    from scipy.spatial import ConvexHull

    hull = corners[ConvexHull(corners, qhull_options="QJ").vertices]
    nxt = np.roll(hull, -1, axis=0)
    edge = nxt - hull
    if np.all(edge[:, 0] * (point - hull)[:, 1] - edge[:, 1] * (point - hull)[:, 0] >= 0):
        return 0.0
    u = np.clip(np.sum((point - hull) * edge, 1) / np.maximum(np.sum(edge * edge, 1), 1e-9), 0, 1)
    return float(np.linalg.norm(hull + edge * u[:, None] - point, axis=1).min())


def _balance(motion, at, low, ground):
    """Metres the weight lies outside of what stands on the ground, in the frames in which body and feet are slow enough to need it there.
    Whoever sits or lies on the ground is carried by more than hands, knees and feet."""
    com, deep = weight(motion, at), np.minimum(*ground.values())
    speed = np.linalg.norm(np.gradient(com, axis=0), axis=1) * FPS if len(com) > 1 else np.zeros(1)
    calm = (speed < STILL) & (at["Hips"][:, 1] - deep > PLACE["Hips"][1] / 2)
    if len(com) > 1:
        for side in SIDES:
            ball = at[names_of(side)["ToeBase"]]
            calm &= (low[side] >= 0.03) | (np.linalg.norm(np.gradient(ball, axis=0), axis=1) * FPS < STILL)
    out = np.zeros(len(com))
    for i in np.flatnonzero(calm):
        corners = []
        for side, s in SIDES.items():
            names = names_of(side)
            if low[side][i] < 0.03:
                foot = motion.turn(names["Foot"])[i]
                corners += [at[names["Foot"]][i] + rot(foot, np.array([x, -0.10, z])) for x in (-0.04, 0.04) for z in (-0.05, 0.22)]
        if corners:
            corners += [at[name][i] for s in SIDES for name in (names_of(s)["Hand"], names_of(s)["LowerLeg"]) if at[name][i, 1] - deep[i] < 0.12]
            out[i] = _outside(com[i, [0, 2]], np.array(corners)[:, [0, 2]])
    return out


def body(motion: Motion, ground: dict[str, np.ndarray] | None = None) -> list[Finding]:
    """What a recorded body does not do, for any motion on the skeleton. Ground follows the two support tracks;
    an ordinary clip without them stands on the rest floor. Check other body parts against the lower surface at that time."""
    out: list[Finding] = []
    at = motion.places()
    if ground is None:
        ground = motion.ground or {side: np.zeros(motion.frames) for side in SIDES}
    lowest = np.minimum(ground["left"], ground["right"])
    for part, (values, limit, said) in _joints(motion).items():
        _report(out, part.split()[0], values, limit, lambda worst, said=said, limit=limit: tr(
            "{what} {n}°，本骨架的参考活动范围是 {limit}° 以内", what=said, n=round(worst), limit=limit))
    if motion.frames > 1:
        for name, parts in (("chest", ("Hips", "Spine2")), ("head", ("Head",)),
                            *((f"{side}{end}", tuple(names_of(side)[p] for p in rows)) for side in SIDES for end, rows in (
                                ("Hand", ("UpperArm", "LowerArm")), ("Foot", ("UpperLeg", "LowerLeg"))))):
            speeds = np.max([np.r_[0, angle(motion.turn(j)[1:], motion.turn(j)[:-1])] * FPS for j in parts], axis=0)
            before = len(out)
            _report(out, name, speeds, FAST, lambda worst: tr("一帧里转过 {n}°，两帧之间的样子不会画出来", n=round(worst / FPS)))
            if len(out) == before and motion.frames > 3:
                # One fast frame between slow ones is a flip, not a swing.
                lone = speeds - np.maximum(np.r_[speeds[1:], 0], np.r_[0, speeds[:-1]])
                _report(out, name, lone, SNAP, lambda worst: tr("只有一帧突然转动，比前后两帧多转 {n}°", n=round(worst / FPS)))
    low = _soles(motion, at, ground)
    for side in SIDES:
        names = names_of(side)
        _report(out, f"{side}Foot", -low[side], UNDER, lambda worst: tr("脚低于地面 {n} 厘米", n=round(worst * 100)))
        _report(out, f"{side}Foot", lowest - at[names["UpperLeg"]][:, 1], UNDER, lambda worst: tr("大腿根部低于地面 {n} 厘米", n=round(worst * 100)))
        _report(out, f"{side}Foot", lowest + 0.03 - at[names["LowerLeg"]][:, 1], UNDER, lambda worst: tr("膝盖低于地面 {n} 厘米", n=round(worst * 100)))
        _report(out, f"{side}Hand", lowest + 0.02 - at[names["Hand"]][:, 1], UNDER, lambda worst: tr("手低于地面 {n} 厘米", n=round(worst * 100)))
    _report(out, "hips", lowest + 0.02 - at["Hips"][:, 1], UNDER, lambda worst: tr("胯低于地面 {n} 厘米", n=round(worst * 100)))
    for side, deep in _through(motion, at).items():
        _report(out, f"{side}Hand", deep, INSIDE, lambda worst: tr("手臂穿进身体 {n} 厘米", n=round(worst * 100)), least=2)
    _report(out, "hips", _balance(motion, at, low, ground), LEAN, lambda worst: tr(
        "重心在两脚范围外 {n} 厘米，身体几乎不动：没有东西托着它时会倒下", n=round(worst * 100)), least=4)
    return out


def _down(stands, times, seconds, loop):
    """The frames in which a foot stands, from its (from, to) seconds."""
    laps = (0, seconds) if loop else (0,)
    return np.any([(times >= a - lap - 1e-6) & (times <= b - lap + 1e-6) for a, b in stands for lap in laps], axis=0) if stands else times < 0


def _heading(design):
    path = design.get("path")
    return path[-1]["face"] - path[0]["face"] if path else 0


def _seam(motion, heading=0):
    """The largest turn of a joint against its neighbour between the last frame and the first."""
    ends = [0, -1]
    apart = [angle(*(mul(inv(motion.turn(PARENT[name])), motion.turn(name))[ends])) for name in motion.turns
             if PARENT[name] is not None and name != "Hips"]
    up = rot(motion.turn("Hips"), Y)[ends]
    return max([*map(float, apart), float(between_degrees(rot(about(Y, heading), up[0]), up[1]))])


def continuity(design, jobs, times, joints, *, shift):
    """One-sided world velocities at cuts, blends, flight edges and section joins. An impact may be intentional.

    For loops, compare after the authored change of heading and net horizontal travel. Subtracting
    scalar speeds would miss a reversal; comparing raw positions would flag every travelling loop.
    """
    out = []
    joins = {part[edge] for part in [*jobs, *(design.get("jumps") or [])] for edge in ("from", "to")}
    for row in (design.get("clips") or [])[1:]:
        joins.update((row["at"], row["at"] + row.get("blend", 0)))
    joins = sorted(t for t in joins if 0 < t < design["seconds"])
    if not joins and not design["loop"]:
        return out
    if len(times) < 3 or np.any(np.diff(times) <= 0):
        return [Finding("clips", 0, times[-1], tr("衔接处没有足够的连续帧测量速度"), False)]
    names = list(joints)
    # The in-place preview removes world travel. Restore it before differentiating, as in the support checks.
    positions = np.stack([joints[name] for name in names], axis=1) + shift[:, None, :]
    velocity = np.diff(positions, axis=0) / np.diff(times)[:, None, None]

    def report(i, incoming, outgoing, text, edges):
        jump = np.linalg.norm(outgoing - incoming, axis=1)
        at = int(jump.argmax())
        largest = tr(
            "{place}相邻帧速度向量的最大变化为 {change} 米/秒，前后速率为 {before} 和 {after} 米/秒",
            place=text, change=f"{jump[at]:.3f}", before=f"{np.linalg.norm(incoming[at]):.3f}",
            after=f"{np.linalg.norm(outgoing[at]):.3f}")
        root = names.index("hips")
        hips = tr("第 {frame} 帧胯部世界速度（X, Y, Z）由 {before} 变为 {after} 米/秒，向量变化量为 {delta} 米/秒",
                  frame=str(i % len(times)), before=np.round(incoming[root], 3).tolist(), after=np.round(outgoing[root], 3).tolist(),
                  delta=f"{jump[root]:.3f}")
        out.append(Finding(names[at], times[i], times[i], f"{largest} · {hips}", False, tuple(edges)))

    # A half-frame landing can distribute an impulse over two samples. Keep both, including
    # the event's true time so both adjacent section sessions see the same measurements.
    samples = {}
    for t in joins:
        right = int(np.searchsorted(times, t))
        frames = [n for n in (right - 1, right) if 0 <= n < len(times)]
        exact = [n for n in frames if abs(times[n] - t) <= 1e-9]  # seconds, round-off in clip start + blend
        for frame in exact or frames:
            samples.setdefault(frame, []).append(t)
    for frame, edges in samples.items():
        if 0 < frame < len(times) - 1:
            report(frame, velocity[frame - 1], velocity[frame], tr("衔接处"), edges)
        else:
            out.append(Finding("clips", times[frame], times[frame], tr("衔接处离首末帧太近，无法同时测量前后速度"), False, tuple(edges)))
    if design["loop"]:
        turn = about(Y, _heading(design))
        hips = positions[:, names.index("hips")]
        end = hips[-1] - hips[0]
        end[1] = 0
        initial = rot(turn, positions[0] - hips[0]) + hips[0] + end
        gap = np.linalg.norm(positions[-1] - initial, axis=1)
        index = int(gap.argmax())
        out.append(Finding(names[index], times[-1], times[-1], tr(
            "沿用水平位移和指定的转向后，循环首尾的最大关节位置差为 {mm} 毫米", mm=f"{gap[index] * 1000:.2f}"), False))
        report(-1, velocity[-1], rot(turn, velocity[0]), tr("循环衔接处"), (0, design["seconds"]))
    return out


def joint_tracks(motion):
    """The same explicit slots as the character's mapped joints."""
    from ..motion_edit import SKELETON_STANDARD_MAPS
    from .rig import STANDARD

    at = motion.places()
    return {slot: at[name] for slot, name in SKELETON_STANDARD_MAPS[STANDARD].items() if name in at}


def findings(design: dict, solved) -> list[Finding]:
    """The body, and what the design asked for and did not get."""
    out: list[Finding] = []
    seconds, loop = float(design["seconds"]), design["loop"]
    for part, short in solved.short.items():
        if design.get(part):
            _report(out, part, short, SHORT, lambda worst: tr("实际位置与指定位置相差 {n} 厘米", n=round(worst * 100)), fails=True)
    for side, off in solved.off.items():
        _report(out, f"{side}Hand", off, OFF, lambda worst: tr("手腕弯不到 thumb 和 fingers 指定的方向，还差 {n}°：手对前臂最多弯 65°，前臂的方向由手的位置和 elbow 决定", n=round(worst)), fails=True)
    for side, slide in solved.slide.items():
        _report(out, f"{side}Foot", slide, 0.25, lambda worst: tr(
            "踩在地上的脚在滑动（每秒 {n} 米）：身体在移动，而这只脚没有自己的步子，也没有让片段的步子带动身体（travel）", n=f"{worst:.1f}"), least=3, fails=True)
    if len(solved.planted) == 2 and not design.get("jumps"):
        up = ~np.any([_down(stands, solved.times, seconds, loop) for stands in solved.planted.values()], axis=0)
        _report(out, "hips", up.astype(float), 0.5, lambda _: tr("两只脚都离开了地面，没有写 jumps：胯的高度只按 hips 的关键点走，不按重力起落"), least=3)
    out += body(solved.motion, solved.ground)
    if loop and (seam := _seam(solved.motion, _heading(design))) > 12:
        out.append(Finding("clips", seconds, seconds, tr("循环的结尾和开头差 {n}°，接回去时会跳一下", n=round(seam))))
    return out
