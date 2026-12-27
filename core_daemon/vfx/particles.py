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


def simulate(layer, gen, births, origin, turn, scale, events=None, air_at=None):
    """States by age: dict of arrays [age, particle, ...], plus the age at which each particle first lands. `air_at`: how fast the
    air moves at these places and frames, where it does not stand still."""
    n = len(births)
    local, outward = _start(layer["area"], gen, n)
    life = np.maximum(1, np.round(_span(layer["life"], gen, n) * FPS)).astype(int)
    size = _span(layer["size"], gen, n) * scale
    speed = _span(layer["speed"], gen, n)
    if layer["direction"] == "axis":
        axis = np.tile([0.0, 1.0, 0.0], (n, 1))
    elif layer["direction"] == "outward":
        axis = outward
    else:
        axis = _ball(gen, n)
    velocity = curves.rotate(turn, _cone(axis, layer["spread"], gen) * speed[:, None])
    start = curves.rotate(turn, local * scale[:, None])
    base = origin if events is None else events
    attached = layer["attached"]
    p = start + (0 if attached else base)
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
                rel = p - (0 if attached else base)
                flat = rel * [1, 0, 1]
                r = np.linalg.norm(flat, axis=1, keepdims=True)
                a -= whirl["pull"] * flat / np.maximum(r, 1e-6)
            blow = 0 if air_at is None else air_at(p, births + age + sub / STEPS)
            v = np.where(resting[:, None], 0, blow + (v - blow + a * dt) * decay)
            q = p + v * dt
            if whirl:
                # The orbit is a direct turn about the axis: it neither gains nor loses radius.
                ang = np.where(resting, 0, whirl["spin"] / np.maximum(r[:, 0], 0.15) * dt)
                rel = q - (0 if attached else base)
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
    late = gen.uniform(a, b, m * n) * length if b > a else np.zeros(m * n)
    return events["frame"][owner] + late, owner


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


def fits(place, shape, held=0):
    """Raises SpecError when numbers of this shape and the `held` bytes an effect has already are more than one effect may have."""
    needs, most = held + 4 * math.prod(shape), const("size.effect_data")
    if needs > most:
        raise SpecError(place, tr("粒子数据太多：到这一层要 {needs} MB，一个特效最多 {most} MB。请减少粒子数量或寿命，把这个阶段缩短，去掉拖尾，或在「设置 → 运行限制」里改大「{limit}」",
                                  needs=math.ceil(needs / 2**20), most=round(most / 2**20), limit=shown("size.effect_data")))


def table(layer, sim, phase, gen, follow=None, held=0):
    """Rows [frame, slot, 12]: position, age 0..1 (-1 not alive), turn, scale, lifetime in seconds. Also the frame
    the table starts at. It runs on past the end of a phase that plays once, until the last particle is gone."""
    loop, end = phase["loop"], phase["frames"]
    births, life = sim["births"], sim["life"]
    n = len(births)
    whole = np.floor(births).astype(int)
    if loop:
        row, count = np.arange(n), n
        first, last = 0, end - 1
    else:
        row, count = slots(whole, life)
        first = int(max(0, whole.min()))
        last = int((whole + life).max() + 1)
    fits(f"layers.{layer['id']}.count", (last - first + 1, count, 12), held)
    rows = np.zeros((last - first + 1, count, 12), "f4")
    rows[..., 3] = -1
    rows[..., 7] = 1
    draw = layer["draw"]
    turn = np.radians(_span(draw["turn"], gen, n)) if draw["type"] == "sprite" else None
    angle = gen.uniform(0, 2 * np.pi, n) if turn is not None else None
    who = np.arange(n)
    for f in range(first, last + 1):
        # Positions at the exact age, between two whole frames of the simulation.
        age = (f - births) % end if loop else f - births
        alive = (age >= 0) & (age <= life)
        i = who[alive]
        if not len(i):
            continue
        lo = np.floor(age[i]).astype(int)
        hi = np.minimum(lo + 1, len(sim["p"]) - 1)
        w = (age[i] - lo)[:, None]
        p = sim["p"][lo, i] * (1 - w) + sim["p"][hi, i] * w
        v = sim["v"][lo, i] * (1 - w) + sim["v"][hi, i] * w
        if follow is not None:
            p = p + follow[f]
        u = age[i] / np.maximum(life[i], 1)
        size = sim["size"][i] * curves.curve(layer["grow"], u)
        r = rows[f - first]
        at = row[i]
        r[at, :3], r[at, 3], r[at, 11] = p, np.minimum(u, 1), life[i] / FPS
        if draw["type"] == "sprite":
            a = angle[i] + turn[i] * age[i] / FPS
            r[at, 6], r[at, 7] = np.sin(a / 2), np.cos(a / 2)
            r[at, 4:6] = 0
            r[at, 8:11] = size[:, None]
            if draw.get("aspect") is not None:
                r[at, 9] *= curves.curve(draw["aspect"], u)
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


def trails(layer, sim, phase, gen, follow=None, points=12, held=0):
    """Ribbons over each particle's recent path: rows [frame, slot, points, 8]: position, width, share, age 0..1 (-1 not alive),
    lifetime in seconds, and how many seconds ago the effect's own place counts for this point."""
    loop, end = phase["loop"], phase["frames"]
    births, life = sim["births"], sim["life"]
    n = len(births)
    memory = layer["trail"]["length"] * FPS
    whole = np.floor(births).astype(int)
    if loop:
        row, count, first, last = np.arange(n), n, 0, end - 1
    else:
        row, count = slots(whole, life)
        first, last = int(max(0, whole.min())), int((whole + life).max() + 1)
    fits(f"layers.{layer['id']}.trail", (last - first + 1, count, points, 8), held)
    rows = np.zeros((last - first + 1, count, points, 8), "f4")
    rows[..., 5] = -1
    share = np.linspace(0, 1, points)
    who = np.arange(n)
    for f in range(first, last + 1):
        age = (f - births) % end if loop else f - births
        alive = (age >= 0) & (age <= life)
        i = who[alive]
        if not len(i):
            continue
        back = np.maximum(age[i][:, None] - memory * share[None, :], 0)
        lo = np.floor(back).astype(int)
        hi = np.minimum(lo + 1, len(sim["p"]) - 1)
        w = (back - lo)[..., None]
        p = sim["p"][lo, i[:, None]] * (1 - w) + sim["p"][hi, i[:, None]] * w
        ago = age[i][:, None] - back
        if follow is not None:
            then = np.mod(f - ago, end) if loop else np.clip(f - ago, 0, len(follow) - 1)
            k = np.minimum(np.floor(then).astype(int), len(follow) - 1)
            later = np.mod(k + 1, end) if loop else np.minimum(k + 1, len(follow) - 1)
            p = p + follow[k] + (follow[later] - follow[k]) * (then - k)[..., None]
        u = age[i] / np.maximum(life[i], 1)
        size = sim["size"][i] * curves.curve(layer["grow"], u) * layer["trail"]["width"]
        r = rows[f - first]
        at = row[i]
        r[at, :, :3] = p
        r[at, :, 3] = size[:, None] * (1 - 0.85 * share)[None, :]
        r[at, :, 4] = 1 - share
        r[at, :, 5] = u[:, None]
        r[at, :, 6] = life[i][:, None] / FPS
        # What stays behind keeps the place of its birth; what moves along was wherever the effect was at that moment.
        r[at, :, 7] = (age[i][:, None] if follow is None else ago) / FPS
    return rows, first
