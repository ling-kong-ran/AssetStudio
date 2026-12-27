"""Solid shapes from parameters. A mesh is (positions, normals, uvs, indices); uv.x wraps around, uv.y runs from
bottom to top."""

from __future__ import annotations

import functools
import json

import numpy as np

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
        profile = spline(np.c_[profile, np.zeros(len(profile))], True, n=max(24, 4 * len(profile)))[0][:, :2]
        profile[:, 0] = np.maximum(profile[:, 0], 0)
    # Even spacing along the outline keeps twists and scrolling pictures undistorted.
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    n = max(len(profile), 2 if not s["twist"] and not s["smooth"] else 24)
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


def spline(points, smooth, step=0.0, n=None):
    """Even samples of a polyline or Catmull-Rom curve, and their distance share 0..1."""
    p = np.array(points, float)
    if smooth and len(p) > 2:
        q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        t = np.linspace(0, 1, 17)[:-1, None]
        parts = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * (b - c) + d - a) * t ** 3)
                 for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
        p = np.vstack([*parts, p[-1:]])
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = n or max(2, len(p))
    at = np.linspace(0, dist[-1], n)
    return np.stack([np.interp(at, dist, p[:, i]) for i in range(3)], 1), np.linspace(0, 1, n)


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


def _tube(s):
    p, v = spline(s["path"], True, n=max(16, 8 * len(s["path"])))
    _, side, up = frames_along(p)
    w = curves.curve(s["width"], v) / 2
    u = np.linspace(0, 1, s["sides"] + 1)
    a = 2 * np.pi * u
    q = p[:, None] + w[:, None, None] * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None])
    q = q.reshape(-1, 3)
    faces = _grid_faces(len(v), len(u))
    return q, _smooth_normals(q, faces), np.stack([np.tile(u, len(v)), np.repeat(v, len(u))], 1), faces.ravel()


def _plate(s):
    """A flat outline with thickness. It has to be star shaped around its middle."""
    p = np.array(s["outline"], float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    centre = p.mean(0)
    inner = centre + (p - centre) * (1 - 0.999 * s["bevel"])
    half = s["thickness"] / 2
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


def _asset(s, load):
    """A model of the library, centred and scaled so that its longest side is `size`."""
    p, n, uv, idx = load(s["asset"])
    lo, hi = p.min(0), p.max(0)
    p = (p - (lo + hi) / 2) * s["size"] / max((hi - lo).max(), 1e-9)
    return p, n, uv, idx


@functools.lru_cache(maxsize=128)
def _cached(raw, seed):
    s = json.loads(raw)
    kind = s["type"]
    if kind == "chunk":
        return _chunk(s, curves.rng(seed, "chunk", raw))
    if kind == "revolve":
        return _revolve(s)
    if kind == "tube":
        return _tube(s)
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
