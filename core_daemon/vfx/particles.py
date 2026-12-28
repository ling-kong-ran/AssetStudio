"""Particle motion, evaluated once here and replayed by every player.

Particles do not touch each other, so each one is integrated from its own birth: all of them advance together by age,
and the table for a frame picks each particle at its own age. A loop therefore joins exactly.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from ..const import const, shown
from ..i18n import tr
from . import curves
from .schema import FPS, SpecError

STEPS = 4
REST = 0.35  # m/s below which a bouncing particle stays down


def _span(value, gen, n):
    lo, hi = value if isinstance(value, list) else (value, value)
    return gen.uniform(lo, hi, n) if hi > lo else np.full(n, float(lo))


def _ball(gen, n):
    v = gen.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _start(area, gen, n):
    """Start offsets and outward directions in the layer's own space."""
    kind = area["type"]
    if kind == "point":
        return np.zeros((n, 3)), _ball(gen, n)
    if kind == "sphere":
        d = _ball(gen, n)
        r = np.ones(n) if area["shell"] else gen.random(n) ** (1 / 3)
        return d * (area["radius"] * r)[:, None], d
    if kind == "disc":
        a = 2 * np.pi * (np.arange(n) + gen.random(n)) / n
        lo, hi = area["inner"] ** 2, max(area["radius"], area["inner"]) ** 2
        r = np.sqrt(lo + (hi - lo) * gen.random(n))
        d = np.stack([np.sin(a), np.zeros(n), np.cos(a)], 1)
        order = gen.permutation(n)
        return (d * r[:, None])[order], d[order]
    if kind == "box":
        p = (gen.random((n, 3)) - 0.5) * np.asarray(area["size"], float)
    else:
        p = gen.random(n)[:, None] * np.asarray(area["end"], float)
    d = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
    return p, d


def _cone(axis, degrees, gen):
    """Directions within a cone around each axis, even over the cap."""
    n = len(axis)
    z = gen.uniform(np.cos(np.radians(degrees)), 1, n)
    a = gen.uniform(0, 2 * np.pi, n)
    s = np.sqrt(np.maximum(0, 1 - z * z))
    local = np.stack([s * np.cos(a), z, s * np.sin(a)], 1)
    return curves.rotate(curves.quat_up_to(axis), local)


class Sown:
    """Where particles start, `offset` metres from a surface of triangles: `chosen` are three numbers from 0 to 1 for each of them, the first for the triangle,
    by area, the others for the place in it. The players do the same with the model that the game gives (src/vfx/skin.ts)."""

    def __init__(self, geometry, offset, n, gen):
        p, normals, _, faces = geometry
        a, b, c = (p[faces.reshape(-1, 3)[:, i]].astype(float) for i in range(3))
        area = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
        # Steps of the golden ratio: those that start one after the other are spread over the whole surface.
        first = (gen.random() + np.arange(n) * 0.6180339887498949) % 1
        self.chosen = np.concatenate([first[:, None], gen.random((n, 2))], 1)
        one = np.minimum(np.searchsorted(area, first * area[-1], side="right"), len(area) - 1)
        root = np.sqrt(self.chosen[:, 1])
        share = np.stack([1 - root, root * (1 - self.chosen[:, 2]), root * self.chosen[:, 2]], 1)
        self.places = share[:, :1] * a[one] + share[:, 1:2] * b[one] + share[:, 2:] * c[one]
        # The axes at each place: y leaves the surface, x runs along the first side of the triangle.
        y = (share[:, :, None] * normals[faces.reshape(-1, 3)[one]]).sum(1)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        x = b[one] - a[one]
        x -= y * (x * y).sum(1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        self.axes = np.stack([x, y, np.cross(x, y)], 2)
        self.places += y * offset
        self.leans = np.zeros((n, 3))  # directions in which they start, in these axes

    def move(self, places, turns):
        """Puts the surface where the model stands when each of them starts."""
        self.places = places + curves.rotate(turns, self.places)
        self.axes = np.stack([curves.rotate(turns, self.axes[:, :, i]) for i in range(3)], 2)

    def outward(self, leans):
        """These directions of the axes at each place, as directions of the effect."""
        self.leans = leans
        return (self.axes * leans[:, None, :]).sum(2)


def simulate(layer, gen, births, origin, turn, scale, events=None, air_at=None, sown=None, beside=None, held=0):
    """States by age: dict of arrays [age, particle, ...], plus the age at which each particle first lands. `air_at`: how fast the
    air moves at these places and frames, where it does not stand still. `sown`: where on a body they start, instead of an area of the layer.
    `beside`: how far the copy of the layer that releases each of them stands from its place. `held`: bytes the effect has already."""
    n = len(births)
    if sown:
        local, outward = sown.places, None
    else:  # each copy fills the area for itself
        local, outward = (np.concatenate(parts) for parts in zip(*(_start(layer["area"], gen, layer["count"]) for _ in range(n // layer["count"])))) \
            if events is None else _start(layer["area"], gen, n)
    life = np.maximum(1, np.round(_span(layer["life"], gen, n) * FPS)).astype(int)
    fits(f"layers.{layer['id']}.life", (int(life.sum()), 12), held)
    size = _span(layer["size"], gen, n) * scale
    speed = _span(layer["speed"], gen, n)
    leaves = sown is not None and layer["direction"] == "outward"
    if layer["direction"] == "axis" or leaves:
        axis = np.tile([0.0, 1.0, 0.0], (n, 1))
    elif layer["direction"] == "outward":
        axis = outward
    else:
        axis = _ball(gen, n)
    lean = _cone(axis, layer["spread"], gen)
    velocity = sown.outward(lean) * speed[:, None] if leaves else curves.rotate(turn, lean * speed[:, None])
    start = local if sown else curves.rotate(turn, local * scale[:, None])
    attached = layer["attached"]
    base = (np.zeros((n, 3)) if attached else origin if events is None else events) + (0 if beside is None else beside)
    p = start + base
    streams = curves.swirl_streams(gen)
    draw = layer["draw"]
    spin = np.radians(_span(draw["spin"], gen, n)) if draw["type"] == "solid" else np.zeros(n)
    tumble = _ball(gen, n)
    pose = curves.quat_axis(_ball(gen, n), gen.uniform(0, 2 * np.pi, n))
    ages = int(life.max()) + 1
    dt = 1 / (FPS * STEPS)
    out = dict(p=np.empty((ages, n, 3)), v=np.empty((ages, n, 3)), q=np.empty((ages, n, 4)))
    landed = np.full(n, -1.0)
    contact, incoming = np.zeros_like(p), np.zeros_like(p)
    resting = np.zeros(n, bool)
    collide = layer.get("collide")
    if collide:
        plane = collide.get("plane")
        normal = np.asarray(plane["normal"] if plane else (0, 1, 0), float)
        normal /= np.linalg.norm(normal)
        offset = (np.dot(plane["position"], normal) if plane else 0.0)
    g, k = layer["gravity"], layer["drag"]
    air, whirl, wind = layer.get("turbulence"), layer.get("vortex"), layer.get("wind")
    decay = np.exp(-k * dt)
    solid = draw["type"] == "solid"
    thick = size * (0.5 * min(draw["shape"].get("stretch", [0.5])) if solid else 0.0)
    v = velocity.copy()
    for age in range(ages):
        out["p"][age], out["v"][age], out["q"][age] = p, v, pose
        for sub in range(STEPS):
            a = np.zeros_like(p)
            a[:, 1] -= g
            if air:
                a += air["strength"] * curves.swirl(p, air["scale"], streams)
            if wind:
                a += np.asarray(wind, float)
            q = p
            if whirl:
                rel = p - base
                flat = rel * [1, 0, 1]
                r = np.linalg.norm(flat, axis=1, keepdims=True)
                a -= whirl["pull"] * flat / np.maximum(r, 1e-6)
            blow = 0 if air_at is None else air_at(p, births + age + sub / STEPS)
            v = np.where(resting[:, None], 0, blow + (v - blow + a * dt) * decay)
            q = p + v * dt
            if whirl:
                # The orbit is a direct turn about the axis: it neither gains nor loses radius.
                ang = np.where(resting, 0, whirl["spin"] / np.maximum(r[:, 0], 0.15) * dt)
                rel = q - base
                c, s = np.cos(ang), np.sin(ang)
                q = q + np.stack([c * rel[:, 0] + s * rel[:, 2] - rel[:, 0], np.zeros(n), -s * rel[:, 0] + c * rel[:, 2] - rel[:, 2]], 1)
            if collide:
                speed_n = v @ normal
                gap = q @ normal - (offset + thick)
                hit = (gap <= 0) & (speed_n < 0) & ~resting
                if hit.any():
                    # Intersection along this substep. Emit at the plane, not at the rebounding
                    # centre on the next whole frame. Project initial penetrations onto it too.
                    prev = p[hit] @ normal - offset - thick[hit]
                    part = np.clip(prev / np.maximum(prev - gap[hit], 1e-12), 0, 1)
                    center = p[hit] + (q[hit] - p[hit]) * part[:, None]
                    center += (offset + thick[hit] - center @ normal)[:, None] * normal
                    first = landed[hit] < 0
                    ids = np.flatnonzero(hit)[first]
                    landed[ids] = age + (sub + part[first]) / STEPS
                    contact[ids] = center[first] - thick[ids, None] * normal
                    incoming[ids] = v[ids]
                    tangent = (v[hit] - speed_n[hit, None] * normal) * (1 - collide["friction"])
                    rebound = -speed_n[hit] * collide["bounce"]
                    still = rebound < REST
                    resting[hit] |= still & (np.linalg.norm(tangent, axis=1) < REST)
                    v[hit] = tangent + np.where(still, 0, rebound)[:, None] * normal
                    q[hit] = center + v[hit] * ((1 - part) * dt)[:, None]
                    spin[hit] *= 1 - 0.7 * collide["friction"]
            p = q
            if solid:
                turn_now = np.where(resting, 0, spin * dt)
                pose = curves.quat_mul(curves.quat_axis(tumble, turn_now), pose)
    if collide:
        out.update(contact=contact, incoming=incoming, normal=normal)
    if sown:
        # What the start speed alone does, slowed down by the air: only this turns with the surface, on another model or when it moves.
        step = decay ** np.arange(1, STEPS * ages) * dt
        gone = np.concatenate([[0], np.cumsum(step)])[::STEPS]
        quick = decay ** (STEPS * np.arange(ages))
        own = speed if leaves else np.zeros(n)
        out.update(sown=sown, heading=sown.outward(lean) if leaves else curves.rotate(turn, lean), far=gone[:, None] * own, quick=quick[:, None] * own)
    out.update(life=life, size=size, landed=np.where(landed > life, -1, landed), births=births)
    return out


def births_of(layer, begin, gen, events):
    """Birth frame of each particle, and the event index it belongs to."""
    n, (a, b) = layer["count"], layer["release"]
    length = layer["length"]
    if events is None:
        u = (np.arange(n) + gen.random(n)) / n if b > a else np.zeros(n)
        return begin + (a + (b - a) * u) * length, None
    m = len(events["frame"])
    owner = np.repeat(np.arange(m), n)
    late = gen.uniform(a, b, m * n) * length if b > a else np.full(m * n, a * length)
    return events["frame"][owner] + begin + late, owner


def alive_at(frame, births, life, end=None):
    """The particles that are there in a frame of a phase, and how old each of them is. In a loop, whose length `end` is, one that lives
    longer than a turn is there once for every turn it is under way."""
    who = np.arange(len(births))
    if end is None:
        age, turn = frame - births, np.zeros(len(births), int)
    else:
        turns = np.floor_divide(life, end) + 1
        who = np.repeat(who, turns)
        turn = np.arange(len(who)) - np.repeat(np.cumsum(turns) - turns, turns)
        age = (frame - births[who]) % end + turn * end
    there = (age >= 0) & (age <= life[who])
    return who[there], age[there], turn[there]


def rows_of(births, life, phase):
    """Where the particles of a layer stand in a table: the row of each one in its first turn, how many rows there are, first and last frame."""
    if phase["loop"]:
        turns = np.floor_divide(life, phase["frames"]) + 1
        return np.cumsum(turns) - turns, int(turns.sum()), 0, phase["frames"] - 1
    whole = np.floor(births).astype(int)
    return *slots(whole, life), int(max(0, whole.min())), int((whole + life).max() + 1)


def slots(births, life):
    """Give particles whose lives do not overlap the same row, so tables hold only what is alive at once."""
    free, busy, rows, count = [], [], np.empty(len(births), int), 0
    for i in np.argsort(births, kind="stable"):
        while busy and busy[0][0] < births[i]:
            heapq.heappush(free, heapq.heappop(busy)[1])
        if free:
            row = heapq.heappop(free)
        else:
            row, count = count, count + 1
        rows[i] = row
        heapq.heappush(busy, (births[i] + life[i] + 1, row))
    return rows, count


def sowing(sim):
    """What a player needs to put particles on another body, rows of 8 by their number: the frame of the phase in which each one starts,
    how many frames it lives, the three numbers that choose its place, and its start direction in the axes there."""
    sown = sim["sown"]
    return np.concatenate([sim["births"][:, None], sim["life"][:, None], sown.chosen, sown.leans], 1).astype("f4")


def fits(place, shape, held=0):
    """Raises SpecError when numbers of this shape and the `held` bytes an effect has already are more than one effect may have."""
    needs, most = held + 4 * math.prod(shape), const("size.effect_data")
    if needs > most:
        raise SpecError(place, tr("粒子数据太多：到这一层要 {needs} MB，一个特效最多 {most} MB。请减少粒子数量或寿命，把这个阶段缩短，去掉拖尾，或在「设置 → 运行限制」里改大「{limit}」",
                                  needs=math.ceil(needs / 2**20), most=round(most / 2**20), limit=shown("size.effect_data")))


def table(layer, sim, phase, gen, follow=None, held=0):
    """Rows [frame, slot, 12]: position, age 0..1 (-1 not alive), turn, scale, lifetime in seconds. Also the frame
    the table starts at. It runs on past the end of a phase that plays once, until the last particle is gone.
    Of particles that start on a body, which stands elsewhere in the game, rows of 16: the position is counted from where the particle
    started and leaves out how far it has gone in its own start direction; that is in 12, and in 13 the number of the particle. A streak
    has its speed where the turn is, xyz along the axes of the effect and w in its own start direction, and its length at rest."""
    end = phase["frames"] if phase["loop"] else None
    births, life = sim["births"], sim["life"]
    n = len(births)
    row, count, first, last = rows_of(births, life, phase)
    sown = sim.get("sown")
    shape = last - first + 1, count, 16 if sown else 12
    fits(f"layers.{layer['id']}.count", shape, held)
    rows = np.zeros(shape, "f4")
    rows[..., 3] = -1
    rows[..., 7] = 1
    draw = layer["draw"]
    turn = np.radians(_span(draw["turn"], gen, n)) if draw["type"] == "sprite" else None
    angle = gen.uniform(0, 2 * np.pi, n) if turn is not None else None
    for f in range(first, last + 1):
        # Positions at the exact age, between two whole frames of the simulation.
        i, age, turns = alive_at(f, births, life, end)
        if not len(i):
            continue
        lo = np.floor(age).astype(int)
        hi = np.minimum(lo + 1, len(sim["p"]) - 1)
        w = (age - lo)[:, None]
        p = sim["p"][lo, i] * (1 - w) + sim["p"][hi, i] * w
        v = sim["v"][lo, i] * (1 - w) + sim["v"][hi, i] * w
        if follow is not None:
            p = p + follow(np.full(len(i), float(f)), i)
        u = age / np.maximum(life[i], 1)
        size = sim["size"][i] * curves.curve(layer["grow"], u)
        r = rows[f - first]
        at = row[i] + turns
        if sown:
            far, quick = (sim[key][lo, i] * (1 - w[:, 0]) + sim[key][hi, i] * w[:, 0] for key in ("far", "quick"))
            heading = sim["heading"][i]
            p = p - sown.places[i] - heading * far[:, None]
            r[at, 12], r[at, 13] = far, i
        r[at, :3], r[at, 3], r[at, 11] = p, np.minimum(u, 1), life[i] / FPS
        if draw["type"] == "sprite":
            a = angle[i] + turn[i] * age / FPS
            r[at, 6], r[at, 7] = np.sin(a / 2), np.cos(a / 2)
            r[at, 4:6] = 0
            r[at, 8:11] = size[:, None]
            if draw.get("aspect") is not None:
                r[at, 9] *= curves.curve(draw["aspect"], u)
        elif draw["type"] == "streak" and sown:
            v = v - heading * quick[:, None]
            # One that stands still points where it would start to.
            still = np.linalg.norm(v, axis=1) + np.abs(quick) < 1e-3
            if layer["direction"] == "outward":
                quick = np.where(still, 1e-3, quick)
            else:
                v = np.where(still[:, None], heading * 1e-3, v)
            r[at, 4:7], r[at, 7] = v, quick
            r[at, 8], r[at, 9], r[at, 10] = size, size * draw["aspect"], size
        elif draw["type"] == "streak":
            fast = np.linalg.norm(v, axis=1)
            d = np.where(fast[:, None] > 1e-4, v / np.maximum(fast, 1e-9)[:, None], [0.0, 1.0, 0.0])
            r[at, 4:8] = curves.quat_up_to(d)
            r[at, 8], r[at, 10] = size, size
            r[at, 9] = size * draw["aspect"] + fast * draw["smear"]
        else:
            q = sim["q"][lo, i]
            r[at, 4:8] = q
            r[at, 8:11] = size[:, None]
    return rows, first


def trail_points(layer, sim, least=12):
    """How many points a trail needs for the ways these particles take: as few as `least` where they are nearly straight, and one for
    every frame, which is all that is known of a way, where they are bent."""
    memory, p = layer["trail"]["length"] * FPS, sim["p"]
    most = max(least, math.ceil(min(memory, len(p) - 1)) + 1)
    broad = np.maximum(np.median(sim["size"]) * curves.highest(layer["grow"]) * curves.highest(layer["trail"]["width"]), 1e-3)
    points = least
    while points < most:
        # How far a way leaves the straight line between two points of the trail, half way from one to the next.
        half = max(1, round(memory / (points - 1) / 2))
        ages = np.arange(half, len(p) - half)
        gap = np.linalg.norm(p[ages] - (p[ages - half] + p[ages + half]) / 2, axis=2)[ages[:, None] + half <= sim["life"]]
        if not len(gap) or np.percentile(gap, 95) <= broad / 10:
            break
        points = min(most, 2 * points)
    return points


def trails(layer, sim, phase, gen, follow=None, held=0):
    """Ribbons over each particle's recent path: rows [frame, slot, points, 8]: position, width, share, age 0..1 (-1 not alive),
    lifetime in seconds, and how many seconds ago the effect's own place counts for this point."""
    end = phase["frames"] if phase["loop"] else None
    births, life = sim["births"], sim["life"]
    memory, wide = layer["trail"]["length"] * FPS, layer["trail"]["width"]
    points = trail_points(layer, sim)
    row, count, first, last = rows_of(births, life, phase)
    fits(f"layers.{layer['id']}.trail", (last - first + 1, count, points, 8), held)
    rows = np.zeros((last - first + 1, count, points, 8), "f4")
    rows[..., 5] = -1
    share = np.linspace(0, 1, points)
    narrows = curves.curve(wide, share) if isinstance(wide, list) else wide * (1 - 0.85 * share)
    for f in range(first, last + 1):
        i, age, turns = alive_at(f, births, life, end)
        if not len(i):
            continue
        back = np.maximum(age[:, None] - memory * share[None, :], 0)
        lo = np.floor(back).astype(int)
        hi = np.minimum(lo + 1, len(sim["p"]) - 1)
        w = (back - lo)[..., None]
        p = sim["p"][lo, i[:, None]] * (1 - w) + sim["p"][hi, i[:, None]] * w
        ago = age[:, None] - back
        if follow is not None:
            p = p + follow((f - ago).ravel(), np.repeat(i, points)).reshape(p.shape)
        u = age / np.maximum(life[i], 1)
        size = sim["size"][i] * curves.curve(layer["grow"], u)
        r = rows[f - first]
        at = row[i] + turns
        r[at, :, :3] = p
        r[at, :, 3] = size[:, None] * narrows[None, :]
        r[at, :, 4] = 1 - share
        r[at, :, 5] = u[:, None]
        r[at, :, 6] = life[i][:, None] / FPS
        # What stays behind keeps the place of its birth; what moves along was wherever the effect was at that moment.
        r[at, :, 7] = (age[:, None] if follow is None else ago) / FPS
    return rows, first
