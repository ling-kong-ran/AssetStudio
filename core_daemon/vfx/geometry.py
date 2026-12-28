"""Solid shapes from parameters. A mesh is (positions, normals, uvs, indices); uv.x wraps around, uv.y runs from
bottom to top."""

from __future__ import annotations

import functools
import json
import math

import numpy as np

from ..sweep import profiles
from . import curves


def _faceted(p, faces, uv=None):
    """Split vertices so that every triangle keeps its own flat normal."""
    a, b, c = (p[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    pos = p[faces].reshape(-1, 3)
    tex = uv[faces].reshape(-1, 2) if uv is not None else _wrap(pos)
    return pos, np.repeat(n, 3, 0), tex, np.arange(len(pos))


def _wrap(p):
    lo, hi = p[:, 1].min(), p[:, 1].max()
    return np.stack([np.arctan2(p[:, 0], p[:, 2]) / (2 * np.pi) + 0.5, (p[:, 1] - lo) / max(hi - lo, 1e-9)], 1)


def _smooth_normals(p, faces, weld=True):
    a, b, c = (p[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    keys = np.unique(np.round(p, 6), axis=0, return_inverse=True)[1].reshape(-1) if weld else np.arange(len(p))
    total = np.zeros((keys.max() + 1, 3))
    for i in range(3):
        np.add.at(total, keys[faces[:, i]], n)
    out = total[keys]
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _icosphere(detail):
    g = (1 + 5 ** 0.5) / 2
    p = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
                  (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float)
    f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
                  (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    for _ in range(detail):
        mids, new = {}, []
        p = list(p)

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in mids:
                m = p[a] + p[b]
                mids[key] = len(p)
                p.append(m / np.linalg.norm(m))
            return mids[key]

        for a, b, c in f:
            x, y, z = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        p, f = np.array(p), np.array(new)
    return p, f


def _chunk(s, gen):
    """An irregular convex-ish body: a sphere cut by random planes, then scaled and tapered."""
    p, f = _icosphere(s["detail"])
    r = np.ones(len(p))
    for _ in range(int(4 + 10 * s["rough"])):
        n = gen.normal(size=3)
        n /= np.linalg.norm(n)
        cut = 1 - s["rough"] * gen.uniform(0.1, 0.55)
        along = p @ n
        r = np.where(along > 0, np.minimum(r, cut / np.maximum(along, 1e-6)), r)
    p = p * np.minimum(r, 1)[:, None] * (1 + s["rough"] * gen.uniform(-0.12, 0.12, len(p)))[:, None]
    p /= np.abs(p).max()
    up = (p[:, 1] + 1) / 2
    p[:, [0, 2]] *= (1 - s["taper"] * up)[:, None]
    p = p * np.asarray(s["stretch"]) / 2
    return _faceted(p, f)


def _grid_faces(rows, cols):
    i = np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]
    a, b, c, d = i.ravel(), i.ravel() + 1, i.ravel() + cols, i.ravel() + cols + 1
    return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])


def _revolve(s):
    profile = np.array(s["profile"], float)
    if s["smooth"]:
        profile = spline(np.c_[profile, np.zeros(len(profile))], True, 24)[0][:, :2]
        profile[:, 0] = np.maximum(profile[:, 0], 0)
    # Even spacing along the outline keeps twists and scrolling pictures undistorted.
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    n = max(len(profile), 2 if not s["twist"] and not s["smooth"] else 24, int(np.ceil(abs(s["twist"]) / TURN)) + 1)
    at = np.unique(np.r_[np.linspace(0, step[-1], n), step])
    ring = np.stack([np.interp(at, step, profile[:, i]) for i in range(2)], 1)
    v = at / max(step[-1], 1e-9)
    u = np.linspace(0, 1, s["sides"] + 1)
    theta = np.radians(s["sweep"]) * u[None, :] + np.radians(s["twist"]) * v[:, None]
    p = np.stack([ring[:, :1] * np.sin(theta), np.repeat(ring[:, 1:], len(u), 1), ring[:, :1] * np.cos(theta)], -1).reshape(-1, 3)
    uv = np.stack([np.tile(u, len(v)), np.repeat(v, len(u))], 1)
    faces = _grid_faces(len(v), len(u))
    if not s["smooth"]:
        return _faceted(p, faces, uv)
    return p, _smooth_normals(p, faces), uv, faces.ravel()


TURN = 7.5  # degrees between two places of what turns
CURVE_DIVISIONS = 16  # chord samples per interval for arc length


def through(p, smooth, each):
    """Subdivide the first axis, preserving each knot. All tracks on the other axes stay paired."""
    p = np.asarray(p, float)
    t = np.linspace(0, 1, each, endpoint=False).reshape((1, each) + (1,) * (p.ndim - 1))
    b, c = p[:-1, None], p[1:, None]
    if not smooth or len(p) == 2:
        pieces = b + (c - b) * t
    else:
        q = np.concatenate((2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]))
        a, d = q[:-3, None], q[3:, None]
        pieces = .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * (b - c) + d - a) * t ** 3)
    return np.concatenate((pieces.reshape((-1, *p.shape[1:])), p[-1:]))


def spline(points, smooth, n, also=()):
    """Places along a polyline or a Catmull-Rom curve, and their share of the way, 0..1: the given points themselves, the shares of
    `also`, and between them as many more as it takes for `n` even steps, four on every piece of a curve."""
    p = np.array(points, float)
    each = 1
    if smooth and len(p) > 2:
        each = CURVE_DIVISIONS
        p = through(p, True, each)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    marks = np.unique(np.r_[dist[::each], np.asarray(also, float) * dist[-1]])
    marks = marks[np.r_[True, np.diff(marks) > 1e-6 * max(dist[-1], 1e-9)]]
    marks[-1] = dist[-1]
    steps = np.maximum(np.ceil(np.diff(marks) / max(dist[-1], 1e-9) * (n - 1) - 1e-6), min(each, 4)).astype(int)
    at = np.concatenate([*(np.linspace(a, b, k, endpoint=False) for a, b, k in zip(marks, marks[1:], steps)), [dist[-1]]])
    return np.stack([np.interp(at, dist, p[:, i]) for i in range(3)], 1), at / dist[-1] if dist[-1] else np.linspace(0, 1, len(at))


def frames_along(p):
    """A turn-minimising side and up vector at each point of a path."""
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    ref = np.array([0, 1.0, 0]) if abs(t[0][1]) < 0.9 else np.array([1.0, 0, 0])
    side = np.cross(ref, t[0])
    sides = []
    for d in t:
        side = side - d * (side @ d)
        size = np.linalg.norm(side)
        side = side / size if size > 1e-9 else np.cross(d, np.array([1.0, 0, 0]))
        sides.append(side)
    sides = np.array(sides)
    return t, sides, np.cross(t, sides)


def _roll_steps(s):
    keys = s["roll"]
    if isinstance(keys, list):
        for (a, start), (b, end) in zip(keys, keys[1:]):
            yield a, b, max(1, math.ceil(abs(end - start) / TURN))


def _sweep(s):
    """A section in a parallel-transport frame. Length coordinates are independent of the surface's turn."""
    marks = curves.times(s["width"])
    if s["type"] == "sweep":
        marks += curves.times(s["height"])
        for a, b, count in _roll_steps(s):
            marks.extend(np.linspace(a, b, count + 1))
    p, v = spline(s["path"], True, 8 * len(s["path"]), marks)
    _, side, up = frames_along(p)
    if s["type"] == "tube":
        u = np.linspace(0, 1, s["sides"] + 1)
        x, y = np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)
        w = curves.curve(s["width"], v)[:, None] / 2
        x, y = w * x, w * y
    else:
        profile = np.array(s["profile"], float)
        if s["closed"]:
            profile = np.vstack((profile, profile[:1]))
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        u /= u[-1]
        section = profiles(profile, *(curves.curve(s[key], v) for key in ("width", "height", "roll")))
        x, y = section[..., 0], section[..., 1]
    q = p[:, None] + x[..., None] * side[:, None] + y[..., None] * up[:, None]
    q = q.reshape(-1, 3)
    faces = _grid_faces(len(v), len(u))
    return q, _smooth_normals(q, faces), np.stack([np.tile(u, len(v)), np.repeat(v, len(u))], 1), faces.ravel()


def _middle(p):
    """The middle of an outline when every point of it is seen from there: one that winds around it once, always the same way."""
    centre = p.mean(0)
    a, b = p - centre, np.roll(p, -1, 0) - centre
    across = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    around = np.arctan2(across, (a * b).sum(1))
    return centre if (across > 0).all() and around.sum() < 7 else None


def _section(p):
    """An outline of any shape as the area inside it. Where its sides cross, all of its parts are filled."""
    import manifold3d

    return manifold3d.CrossSection([p], manifold3d.FillRule.NonZero)


def outlines(points):
    """The closed lines around the area of an outline, empty when it has none."""
    p = np.array(points, float)
    size = max(np.ptp(p, axis=0).max(), 1e-9)
    return _section((p - p.min(0)) / size * 1000).to_polygons()


def _plate(s):
    """A flat outline with thickness. The bevel rises from its border; where every point is seen from the middle it ends in one."""
    p = np.array(s["outline"], float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    centre, half = _middle(p), s["thickness"] / 2
    if centre is None:
        verts, faces = _roofed(p, half, s["bevel"])
    else:
        inner = centre + (p - centre) * (1 - 0.999 * s["bevel"])
        n = len(p)
        rim = half * (1 - s["bevel"])
        verts = np.vstack([np.c_[p, np.full(n, rim)], np.c_[inner, np.full(n, half)], np.c_[p, np.full(n, -rim)], np.c_[inner, np.full(n, -half)],
                           [[*centre, half], [*centre, -half]]])
        faces = []
        for i in range(n):
            j = (i + 1) % n
            faces += [(i, j, n + j), (i, n + j, n + i), (n + i, n + j, 4 * n)]
            faces += [(2 * n + j, 2 * n + i, 3 * n + i), (2 * n + j, 3 * n + i, 3 * n + j), (3 * n + j, 3 * n + i, 4 * n + 1)]
            if rim > 1e-9:
                faces += [(2 * n + i, 2 * n + j, j), (2 * n + i, j, i)]
        faces = np.array(faces)
    lo, hi = p.min(0), p.max(0)
    uv = (verts[:, :2] - lo) / np.maximum(hi - lo, 1e-9)
    return _faceted(verts, faces, uv)


def _roofed(p, half, bevel, steps=12):
    """The same for an outline of any other shape: the bevel is as high as a place is far from the nearest side, in `steps` lines around it."""
    import manifold3d

    low, size = p.min(0), max(np.ptp(p, axis=0).max(), 1e-9) / 1000  # the library counts in whole parts of a unit
    whole = _section((p - low) / size)

    def inside(far):
        return whole.offset(-far, manifold3d.JoinType.Miter, 2.0).to_polygons() if far else whole.to_polygons()

    near, deep = 0.0, 500.0
    for _ in range(24):  # how far the place farthest from every side is from them
        middle = (near + deep) / 2
        near, deep = (middle, deep) if inside(middle) else (near, middle)
    lines = [inside(near * bevel * k / steps) for k in range(steps + 1)] if bevel else [inside(0)]
    verts, faces, count = [], [], 0
    for k, (outer, inner) in enumerate(zip(lines, [*lines[1:], []])):
        rings = [*outer, *(ring[::-1] for ring in inner)]
        high = [half * (1 - bevel + bevel * k / steps)] * len(outer) + [half * (1 - bevel + bevel * (k + 1) / steps)] * len(inner)
        flat = np.concatenate(rings)
        top = np.c_[flat * size + low, np.repeat(high, [len(ring) for ring in rings])]
        cut = np.asarray(manifold3d.triangulate(rings))
        verts += [top, top * [1, 1, -1]]
        faces += [cut + count, cut[:, ::-1] + count + len(top)]
        if k == 0 and bevel < 1:
            at = 0
            for ring in outer:
                i = np.arange(len(ring)) + at
                j, below = np.roll(i, -1), len(top)
                faces += [np.stack([i + below, j + below, j], 1) + count, np.stack([i + below, j, i], 1) + count]
                at += len(ring)
        count += 2 * len(top)
    return np.concatenate(verts), np.concatenate(faces)


def corners(shape):
    """About how many corners a shape will have, before it is built."""
    kind = shape["type"]
    if kind == "chunk":
        return 60 * 4 ** min(shape["detail"], 60)
    if kind == "tube":
        return 8 * len(shape["path"]) * (shape["sides"] + 1)
    if kind == "sweep":
        marks = sum(len(curves.times(shape[k])) for k in ("width", "height")) + sum(n + 1 for _, _, n in _roll_steps(shape))
        return (12 * len(shape["path"]) + 4 * marks) * (len(shape["profile"]) + int(shape["closed"]))
    if kind == "revolve":
        rings = max(24, (4 if shape["smooth"] else 1) * len(shape["profile"]), abs(shape["twist"]) / TURN)
        return int(rings * (shape["sides"] + 1) * (1 if shape["smooth"] else 6))
    return 24 * len(shape["outline"]) if kind == "plate" else 0


# A person who stands upright, in metres: lines with a thickness around them, each from one end to the other.
FIGURE = [((0, 1.66, 0), (0, 1.66, 0), 0.115), ((0, 1.4, 0), (0, 1.6, 0), 0.065), ((0, 1.04, 0), (0, 1.33, 0), 0.17), ((0, 0.86, 0), (0, 0.98, 0), 0.14),
          *(((0.1105 * side, 0.1, 0), (0.0895 * side, 0.8, 0), 0.075) for side in (-1, 1)),
          *(((0.31 * side, 0.893, 0), (0.23 * side, 1.387, 0), 0.052) for side in (-1, 1))]


def _outside_figure(p):
    """How far places are outside the figure, negative inside. Its parts run into each other."""
    out = np.full(len(p), np.inf)
    for a, b, r in FIGURE:
        a, way = np.array(a), np.subtract(b, a)
        along = np.clip(((p - a) * way).sum(1) / max((way * way).sum(), 1e-12), 0, 1)
        d = np.linalg.norm(p - a - along[:, None] * way, axis=1) - r
        near = np.maximum(0.05 - np.abs(out - d), 0) if np.isfinite(out[0]) else 0
        out = np.minimum(out, d) - near ** 2 / 0.2
    return out


@functools.lru_cache(maxsize=1)
def _figure(cell=0.024):
    """One closed skin around the figure, one metre high, its feet on the ground: a net with a knot in every cell that the skin runs through."""
    def slopes(p):
        n = np.stack([_outside_figure(p + step) - _outside_figure(p - step) for step in np.eye(3) * 1e-4], 1)
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    size = np.array([34, 78, 18])  # even, so that both sides are alike
    corner = np.array([-size[0] / 2, -1, -size[2] / 2]) * cell
    at = np.stack(np.meshgrid(*(np.arange(n + 1) for n in size), indexing="ij"), -1)
    inside = (_outside_figure((at * cell + corner).reshape(-1, 3)) < 0).reshape(at.shape[:3])
    eight = np.stack([inside[i:size[0] + i, j:size[1] + j, k:size[2] + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    cells = eight.any(0) & ~eight.all(0)
    knot = np.full(cells.shape, -1)
    knot[cells] = np.arange(cells.sum())
    p = (np.argwhere(cells) + 0.5) * cell + corner
    for _ in range(4):
        p = p - _outside_figure(p)[:, None] * slopes(p)
    faces = []
    for axis in range(3):
        # Every edge of the grid with one end inside has four cells around it, whose knots are a face.
        low = [slice(1, n) for n in size]
        low[axis] = slice(0, size[axis])
        high = list(low)
        high[axis] = slice(1, size[axis] + 1)
        a, b = inside[tuple(low)], inside[tuple(high)]
        one, two = (axis + 1) % 3, (axis + 2) % 3
        for goes_out in (True, False):
            edge = np.argwhere(a & ~b if goes_out else b & ~a) + [int(i != axis) for i in range(3)]
            around = []
            for i, j in ((1, 1), (0, 1), (0, 0), (1, 0)) if goes_out else ((1, 1), (1, 0), (0, 0), (0, 1)):
                step = np.zeros(3, int)
                step[one], step[two] = i, j
                around.append(knot[tuple((edge - step).T)])
            q = np.stack(around, 1)
            # Cut along the shorter way across, which follows the shape.
            short = np.linalg.norm(p[q[:, 0]] - p[q[:, 2]], axis=1) <= np.linalg.norm(p[q[:, 1]] - p[q[:, 3]], axis=1)
            faces += [q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [1, 2, 3]], q[~short][:, [1, 3, 0]]]
    n, foot = slopes(p), p[:, 1].min()
    p = (p - [0, foot, 0]) / (p[:, 1].max() - foot)
    return p, n, _wrap(p), np.concatenate(faces).ravel()


def registration(s, rest, points):
    """Use the file pose as the common pivot and scale, even as the vertices move."""
    if s.get("fileScale") is not None:
        return points.astype(float) * s["fileScale"]
    lo, hi = rest.min(0).astype(float), rest.max(0).astype(float)
    return (points - (lo + hi) / 2) * (s["size"] / (hi - lo).max())


def _asset(s, load):
    p, n, uv, idx = load(s["asset"])
    p = registration(s, p, p)
    return p, n, _wrap(p) if s.get("projection") == "cylindrical" else uv, idx


@functools.lru_cache(maxsize=128)
def _cached(raw, seed):
    s = json.loads(raw)
    kind = s["type"]
    if kind == "chunk":
        return _chunk(s, curves.rng(seed, "chunk", raw))
    if kind == "revolve":
        return _revolve(s)
    if kind in ("tube", "sweep"):
        return _sweep(s)
    return _plate(s)


def build(shape, seed, load=None):
    if shape["type"] == "asset":
        mesh = _asset(shape, load)
    elif shape["type"] == "figure":
        p, n, uv, idx = _figure()
        mesh = p * shape["height"], n, uv, idx
    else:
        mesh = _cached(json.dumps(shape, sort_keys=True), seed)
    p, n, uv, idx = mesh
    return (np.asarray(p, "<f4"), np.asarray(n, "<f4"), np.asarray(uv, "<f4"), np.asarray(idx, "<u4"))


def quad():
    """Unit picture in the XY plane, facing +Z."""
    p = np.array([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], "<f4")
    return p, np.tile(np.array([0, 0, 1], "<f4"), (4, 1)), (p[:, :2] + 0.5).astype("<f4"), np.array([0, 1, 2, 0, 2, 3], "<u4")


def sheet(cells):
    """Unit picture lying on the ground, facing +Y, top of the picture towards -Z."""
    u = np.linspace(0, 1, cells + 1)
    x, y = np.meshgrid(u, u)
    p = np.stack([x.ravel() - 0.5, np.zeros(x.size), 0.5 - y.ravel()], 1)
    f = _grid_faces(cells + 1, cells + 1)
    return (p.astype("<f4"), np.tile(np.array([0, 1, 0], "<f4"), (len(p), 1)),
            np.stack([x.ravel(), y.ravel()], 1).astype("<f4"), f.ravel().astype("<u4"))
