"""Pictures of a design: parametric masks, the shared noise tile and the user's own textures.

A mask is RGBA: red is the pattern, green the order in which `reveal` uncovers it (0 first), blue the height for
relief, alpha the pattern times FAINT. A glow multiplies the pattern by up to 60, which makes the 256 steps of one channel
visible where it fades out, so the players take the larger of red and alpha / FAINT.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import re

import numpy as np
from PIL import Image

from ..const import const
from ..image_limits import open_texture
from ..memory_cache import MemoryCache, digest
from ..references import open_picture
from ..store import Problem
from .curves import curve, from_srgb, rng

SIZE = 512
FAINT = 16
NOISE = 256
DATA_URL = "data:image/png;base64,"


def _smooth(lo, hi, x):
    t = np.clip((x - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def _grid(n=SIZE):
    v = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(v, -v)
    return x, y, np.hypot(x, y), np.arctan2(x, y)


def value_noise(gen, n, cells, along=None):
    """Tileable value noise in 0..1, with `cells` across and `along` (or the same number) down the picture."""
    along = along or cells

    def axis(count):
        # With fine grids, generate only the sites touched by the pixels, even for very large periods.
        if count > n:
            pairs = [divmod((2 * i + 1) * count, 2 * n) for i in range(n)]
            sites = sorted({(q + shift) % count for q, _ in pairs for shift in (0, 1)})
            by_site = {q: i for i, q in enumerate(sites)}
            a = np.array([by_site[q] for q, _ in pairs])
            b = np.array([by_site[(q + 1) % count] for q, _ in pairs])
            f = np.array([r for _, r in pairs]) / (2 * n)
            count = len(sites)
        else:
            u = (np.arange(n) + 0.5) / n * count
            i = np.floor(u).astype(int)
            a, b, f = i % count, (i + 1) % count, u - i
        return a, b, f * f * f * (f * (f * 6 - 15) + 10), count

    a, b, f, columns = axis(cells)
    c, d, g, rows = axis(along)
    lattice = gen.random((rows, columns))
    top = lattice[c][:, a] * (1 - f) + lattice[c][:, b] * f
    low = lattice[d][:, a] * (1 - f) + lattice[d][:, b] * f
    return top * (1 - g[:, None]) + low * g[:, None]


def fbm(gen, n, cells, octaves=5, gain=0.55):
    out, weight, total = np.zeros((n, n)), 1.0, 0.0
    for _ in range(octaves):
        if cells * 2 > n:
            break
        out += weight * value_noise(gen, n, cells)
        total += weight
        weight *= gain
        cells *= 2
    return out / total


def _spread(a):
    """Stretch to the full 0..1 range with a flat histogram, so thresholds remove an even share."""
    order = np.argsort(a, axis=None)
    out = np.empty(a.size)
    out[order] = np.linspace(0, 1, a.size)
    return out.reshape(a.shape)


def _cells(gen, n, count, irregular, wrap):
    """Distance to the border between the two nearest of `count` points, and the nearest point's id."""
    side = max(1, round(np.sqrt(count)))
    rows = max(1, round(count / side))
    gx, gy = np.meshgrid(np.arange(side), np.arange(rows))
    px = (gx + 0.5 * (gy % 2) + 0.25 + (gen.random(gx.shape) - 0.5) * irregular) / side
    py = (gy + 0.5 + (gen.random(gx.shape) - 0.5) * irregular) / rows
    pts = np.stack([px.ravel(), py.ravel()], 1) % 1
    ids = np.arange(len(pts))
    offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)] if wrap else [(0, 0)]
    allp = np.concatenate([pts + o for o in offsets])
    alli = np.concatenate([ids] * len(offsets))
    from scipy.spatial import cKDTree

    v = (np.arange(n) + 0.5) / n
    x, y = np.meshgrid(v, v)
    q = np.stack([x.ravel(), y.ravel()], 1)
    if len(allp) < 2:
        return np.ones((n, n)), np.zeros((n, n), int)
    dist, near = cKDTree(allp).query(q, k=2)
    a, b = allp[near[:, 0]], allp[near[:, 1]]
    gap = ((dist[:, 1] ** 2 - dist[:, 0] ** 2) / (2 * np.linalg.norm(a - b, axis=1))) * side
    return gap.reshape(n, n), alli[near[:, 0]].reshape(n, n)


@functools.lru_cache(maxsize=1)
def noise_png() -> bytes:
    """One tile for every design: red clouds, green cells, blue streaks, alpha veins."""
    gen = rng(0, "noise")
    n = NOISE
    clouds = _spread(fbm(gen, n, 4, 6, 0.6))
    gap, _ = _cells(gen, n, 36, 0.9, True)
    cells = _spread(gap)
    # Streaks run along v: noise that is fine across and coarse along.
    lines = sum(w * value_noise(gen, n, c, d) for c, d, w in ((8, 1, 1.0), (16, 2, 0.8), (32, 3, 0.55), (64, 5, 0.3)))
    streaks = _spread(lines)
    ridge = 1 - np.abs(2 * fbm(gen, n, 4, 5, 0.55) - 1)
    veins = _spread(ridge)
    return _png(np.stack([clouds, cells, streaks, veins], -1))


def _png(rgba):
    out = io.BytesIO()
    Image.fromarray(np.round(np.clip(rgba, 0, 1) * 255).astype("u1"), "RGBA").save(out, "PNG", compress_level=6)
    return out.getvalue()


def _pattern_png(v, order, height):
    # Rounded down, or a step of red could lie above the finer value in alpha.
    return _png(np.stack([np.floor(np.clip(v, 0, 1) * 255) / 255, order, height, v * FAINT], -1))


def _pattern(m, gen):
    kind = m["type"]
    x, y, r, a = _grid()
    order = np.clip(r, 0, 1)
    if kind == "full":
        v = np.ones_like(r)
        order = (1 - y) / 2
    elif kind == "disc":
        # A crisp disc has an edge; the softer it is, the more it falls off like light around a lamp. The two shapes are
        # multiplied: even a small share of the crisp one added on would turn into a white ball at a high brightness.
        t = np.clip((r - m["inner"]) / max(0.01, (1 - m["inner"]) * m["softness"]), 0, 1)
        v = (1 - _smooth(0, 1, t)) ** (1 - m["softness"]) * ((1 - t) ** 2 / (1 + 16 * t * t)) ** m["softness"]
    elif kind == "ring":
        edge = m["width"] / 2
        v = 1 - _smooth(edge * (1 - m["softness"]), edge * (1 + 3 * m["softness"]) + 0.004, np.abs(r - m["radius"]))
        v *= 1 - _smooth(0.96, 1, r)
    elif kind == "rays":
        v = np.exp(-(r / max(0.02, 0.55 * m["core"])) ** 2) if m["core"] else np.zeros_like(r)
        n = m["count"]
        ways = np.array([(2 * np.pi * (i + gen.uniform(-0.45, 0.45) * m["variation"]) / n, 1 - m["variation"] * gen.uniform(0, 0.75)) for i in range(n)])
        here = np.round(a / (2 * np.pi) * n).astype(int)
        for i in range(n) if n <= 49 else range(-24, 25):  # of very many only the nearest ones reach a pixel
            angle, size = ways[i] if n <= 49 else np.moveaxis(ways[(here + i) % n], -1, 0)
            d = np.angle(np.exp(1j * (a - angle)))
            w = np.pi / n * m["width"]
            fade = np.clip(1 - r / size, 0, 1)
            v = np.maximum(v, np.exp(-(d * r / np.maximum(w * r * fade + 0.004, 1e-6)) ** 2) * fade ** 0.7 * (np.cos(d) > 0))
    elif kind == "streak":
        s = (y + 1) / 2
        body = np.where(s > 0.5, 1 - _smooth(1 - 0.5 * m["head"], 1.0, s) , 1.0)
        taper = np.clip(s / max(m["tail"], 1e-3), 0, 1) ** 0.75
        half = m["width"] * body * taper
        v = (1 - _smooth(half * (1 - m["softness"]), half + 1e-4, np.abs(x))) * _smooth(0, 0.04, s) * _smooth(0, 0.03, 1 - s) * taper
        order = s
    elif kind == "polygon":
        wedge = np.pi / m["sides"]
        d = (a % (2 * wedge)) - wedge
        flat = np.cos(wedge) / np.cos(d)
        k = m["roundness"]
        rim = 0.96 * (flat + (1 - flat) * k if k > 0 else flat * (1 + k * (1 - np.abs(d) / wedge)))
        q = r / np.maximum(rim, 0.05)
        soft = max(m["softness"] * 0.5, 2 / SIZE)  # not sharper than a pixel
        v = 1 - _smooth(1 - soft, 1.0, q)
        if m["hollow"]:
            v *= _smooth(m["hollow"] - soft, m["hollow"], q)
        order = np.clip(q, 0, 1)
    elif kind == "cells":
        gap, ids = _cells(gen, SIZE, m["count"], m["irregular"], False)
        line = 1 - _smooth(m["width"] / 2, m["width"] / 2 + 0.05, gap)
        v = line if m["invert"] else 1 - line
        held = np.bincount(ids.ravel())
        centre = np.where(held, np.bincount(ids.ravel(), order.ravel()) / np.maximum(held, 1), 1)
        order = np.clip(centre[ids], 0, 1)
        v = v * (1 - _smooth(0.9, 1.0, r))
        return v, order, np.clip(gap * 2.2, 0, 1) * (1 - _smooth(0.9, 1.0, r))
    elif kind == "puff":
        n1 = fbm(gen, SIZE, max(2, round(2 * m["lumps"])), 6, 0.55)
        n1 = _spread(n1)
        edge = r + (n1 - 0.35) * 0.75 * m["ragged"]
        v = (1 - _smooth(1 - 0.98 * max(m["softness"], 0.02), 1.0, edge)) * (1 - _smooth(0.86, 1.0, r))
        v *= 1 - 0.55 * m["ragged"] * (1 - n1)
        return v, order, v * n1
    elif kind == "band":
        v = 1 - _smooth(1 - m["softness"], 1, np.abs(x))
        if m["ends"]:
            v *= 1 - _smooth(1 - m["ends"], 1, np.abs(y))
        order = (y + 1) / 2
    elif kind == "valueNoise":
        v = value_noise(gen, SIZE, *m["grid"])
        return v, v, v
    elif kind == "axes":
        order = (y + 1) / 2
        v = curve(m["u"], (x[0] + 1) / 2)[None, :] * curve(m["v"], order[:, 0])[:, None]
    else:
        raise AssertionError(kind)
    return v, order, v


def _transform(uv, mapping):
    """Inverse map as in the players, U to the right and V upwards."""
    u, v = uv[0] - .5, uv[1] - .5
    radians = np.deg2rad(mapping["rotation"])
    c, s = np.cos(radians), np.sin(radians)
    return ((u * c + v * s) * mapping["tiles"][0] + .5 - mapping["offset"][0],
            (v * c - u * s) * mapping["tiles"][1] + .5 - mapping["offset"][1])


def _sample(field, uv, wrap):
    from scipy.ndimage import map_coordinates

    u, v = uv
    repeat = wrap == "repeat"
    if repeat:
        u, v = u % 1, v % 1
    pixels = ((1 - v) * field.shape[0] - .5, u * field.shape[1] - .5)
    out = map_coordinates(field, pixels, order=1, mode="grid-wrap" if repeat else "nearest")
    if not repeat:
        out[(u < 0) | (v < 0) | (u > 1) | (v > 1)] = 0
    return out


def _raw(m, seed, sources=None, along=None):
    if m["type"] == "pixels":
        # Colour uses the ordinary image filter. Individual channels are straight
        # scalar data, so RGB must not be premultiplied by alpha when resized.
        with Image.open(io.BytesIO(base64.b64decode(sources[m["texture"]].removeprefix(DATA_URL)))) as raw:
            image = raw.convert("RGBA")
            if m["channel"] != "value":
                image = image.getchannel({"red": 0, "green": 1, "blue": 2, "alpha": 3}[m["channel"]])
            image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            data = np.asarray(image if along is None else _laid(image, along, 1, 1), np.float32) / 255
            v = _brightness(data) if m["channel"] == "value" else data
        return v, np.minimum(_grid()[2], 1), v
    # The stream belongs to the operand; changing a blend, reordering rows or toggling bypass never reseeds it.
    raw = json.dumps(m, sort_keys=True)
    return _pattern(m, rng(m.get("seed", seed), "mask", raw))


def _blend(a, b, mode):
    if mode == "replace":
        return b
    if mode == "screen":
        return 1 - (1 - a) * (1 - b)
    if mode == "difference":
        return np.abs(a - b)
    fn = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply, "min": np.minimum, "max": np.maximum}
    return np.clip(fn[mode](a, b), 0, 1)


class _PathUV:
    """The same arc-length coordinates for both directions, in the physical aspect of a flipbook cell."""

    def __init__(self, op, aspect):
        from .geometry import CURVE_DIVISIONS, through

        self.aspect = aspect
        self.width = op["width"]
        widths = [k[1] for k in self.width] if isinstance(self.width, list) else [self.width]
        self.radius = max(widths) / 2
        points = np.asarray(op["path"], dtype=float) * [aspect, 1]
        if op["smooth"] and len(points) > 2:
            points = through(points, True, CURVE_DIVISIONS)
        # A cubic can return to the same position at two successive samples. Such an interval
        # contributes no length. The authored consecutive points have already been checked.
        delta = np.diff(points, axis=0)
        lengths = np.hypot(delta[:, 0], delta[:, 1])
        self.points = points[np.r_[True, lengths > 0]]
        self.lengths = lengths[lengths > 0]
        self.tangent = delta[lengths > 0] / self.lengths[:, None]
        self.distance = np.r_[0., self.lengths.cumsum()]
        self.length = self.distance[-1]
        self.distance /= self.length
        self.shrinks = min(widths) < aspect or self.length < 1
        self.axis = None
        if op["smooth"] and len(points) > 2:
            # A single normal at each knot. Switching segment normals at a bend would leave a
            # saw-tooth edge on a line running along the outside of the path.
            at = self.tangent[:-1] + self.tangent[1:]
            norm = np.hypot(at[:, 0], at[:, 1])
            # At an exact reversal each side of the cusp keeps its own normal.
            self.axis = np.divide(at, norm[:, None], out=np.zeros_like(at), where=norm[:, None] > 0)
            self.axis = np.vstack((self.tangent[0], self.axis, self.tangent[-1]))

    def straighten(self, uv):
        u, v = uv
        along = v[:, 0]
        x, y = (np.interp(along, self.distance, axis)[:, None] for axis in self.points.T)
        i = np.searchsorted(self.distance[1:-1], along)
        tx, ty = self.tangent[i].T
        if self.axis is not None:
            dx, dy = (np.interp(along, self.distance, axis) for axis in self.axis.T)
            norm = np.hypot(dx, dy)
            tx = np.divide(dx, norm, out=tx.copy(), where=norm > 0)
            ty = np.divide(dy, norm, out=ty.copy(), where=norm > 0)
        across = (u - .5) * curve(self.width, along)[:, None]
        return (x + ty[:, None] * across) / self.aspect, y - tx[:, None] * across

    def bend(self, uv, *, coverage=None):
        x, y = uv[0] * self.aspect, uv[1]
        # An uncovered pixel samples outside the tile in clip mode. Restrict the projections
        # to each segment's bounds. No pixels × path samples temporary is needed.
        u, v = np.full_like(x, -1.), np.zeros_like(y)
        best = np.full_like(x, np.inf)
        xs, ys = x[0], -y[:, 0]
        for i, ((ax, ay), (bx, by)) in enumerate(zip(self.points, self.points[1:])):
            r = self.radius
            x0 = np.searchsorted(xs, min(ax, bx) - r)
            x1 = np.searchsorted(xs, max(ax, bx) + r, side="right")
            y0 = np.searchsorted(ys, -max(ay, by) - r)
            y1 = np.searchsorted(ys, -min(ay, by) + r, side="right")
            if x0 >= x1 or y0 >= y1:
                continue
            area = np.s_[y0:y1, x0:x1]
            dx, dy = x[area] - ax, y[area] - ay
            tx, ty = self.tangent[i]
            projected = (dx * tx + dy * ty) / self.lengths[i]
            if self.axis is not None:
                # Intersect neighbouring cross sections by their signed distances. Interior
                # seams have the same section on both adjacent segments in either direction.
                t0, t1 = self.axis[i:i + 2]
                if t0.any() and t1.any():
                    before = dx * t0[0] + dy * t0[1]
                    after = ((bx - ax) - dx) * t1[0] + ((by - ay) - dy) * t1[1]
                    inside = (before >= 0) & (after >= 0)
                    np.divide(before, before + after, out=projected, where=inside & (before + after > 0))
                else:
                    inside = (projected >= 0) & (projected <= 1)
            fraction = np.clip(projected, 0, 1)
            along = self.distance[i] + fraction * (self.distance[i + 1] - self.distance[i])
            across = np.copysign(np.hypot(dx - (bx - ax) * fraction, dy - (by - ay) * fraction), dx * ty - dy * tx)
            width = curve(self.width, along)
            hit = np.abs(across) <= width * .5
            if self.axis is not None:
                hit &= inside
            if i == 0:
                hit &= projected >= 0
            if i + 1 == len(self.lengths):
                hit &= projected <= 1
            if coverage is not None:
                # Two segments may legitimately meet at one cross section. Only different
                # positions along the path competing for the same pixel constitute an overlap.
                seen = coverage[area]
                collision = hit & (seen > 0) & (np.abs(v[area] - along) > 8 * np.finfo(float).eps)
                seen[hit & (seen == 0)] = 1
                seen[collision] = 2
            hit &= np.abs(across) < best[area]
            best[area][hit] = np.abs(across[hit])
            u[area][hit] = .5 + across[hit] / width[hit]
            v[area][hit] = along[hit]
        return u, v


def _read_plane(src, alpha, shrink):
    """Keep a fixed source per cell. A summed-area table replaces that copy for minification."""
    if not shrink:
        return src.copy() if alpha is None else src * alpha
    table = np.zeros((src.shape[0] + 1, src.shape[1] + 1), dtype=float)
    inner = table[1:, 1:]
    if alpha is not None:
        np.multiply(src, alpha, out=inner)
        src = inner
    # Double precision for subtracting large sums at the far edge of the cell.
    baseline = src.mean(dtype=float)
    np.subtract(src, baseline, out=inner, dtype=float)
    np.cumsum(inner, axis=1, out=inner)
    np.cumsum(inner, axis=0, out=inner)
    return table, baseline


def _footprint(coord, path, w, h):
    """Average the source pixels covered by one output pixel in length/width coordinates.
    Bilinear interpolation of a cumulative sum integrates fractional boundary pixels too."""
    from scipy.ndimage import map_coordinates

    u, v = coord
    covered = u >= 0
    x, y = u[covered] * w, (1 - v[covered]) * h
    rx = .5 * np.maximum(1., path.aspect / curve(path.width, v[covered]))
    ry = .5 * max(1., 1. / path.length)
    x0, x1 = np.maximum(0, x - rx), np.minimum(w, x + rx)
    y0, y1 = np.maximum(0, y - ry), np.minimum(h, y + ry)
    area = (x1 - x0) * (y1 - y0)

    def average(plane):
        table, baseline = plane
        def at(y, x):
            return map_coordinates(table, (y, x), order=1)
        result = np.zeros_like(u)
        result[covered] = baseline + ((at(y1, x1) - at(y1, x0)) - (at(y0, x1) - at(y0, x0))) / area
        return np.clip(result, 0, 1, out=result)
    return average


def _operate(values, operations, seed, sources, along, grid=(1, 1)):
    """Process straight channels in place. A transform always reads the complete preceding channel.
    UVs and intermediates only occupy a strip at a time, even for a full-resolution image."""
    cols, rows = grid
    h, w = next(iter(values.values())).shape
    for row in operations:
        if row.get("bypass"):
            continue
        op, write = row["apply"], row["write"]
        kind = op["type"]
        resample = kind in ("transform", "displace", "straighten", "bend")
        keys = values.keys() if write == "all" else ("red", "green", "blue") if write == "rgb" else (write,)
        operand = _raw(op["mask"], seed, sources, along)[0] if kind in ("blend", "displace") else None
        for iy in range(rows):
            top, bottom = round(h * iy / rows), round(h * (iy + 1) / rows)
            for ix in range(cols):
                left, right = round(w * ix / cols), round(w * (ix + 1) / cols)
                area = np.s_[top:bottom, left:right]
                width, height = right - left, bottom - top
                path = _PathUV(op, width / height) if kind in ("straighten", "bend") else None
                shrink = kind == "bend" and path.shrinks
                # Sampling all RGBA channels together must not leak colour from transparent
                # pixels. Channel-only operations explicitly work on the unassociated values.
                alpha = values["alpha"][area] if resample and write == "all" and "alpha" in keys else None
                inputs = {k: _read_plane(values[k][area], None if k == "alpha" else alpha, shrink)
                          for k in keys} if resample else {}
                strip = max(1, SIZE * SIZE // width)
                for y in range(0, height, strip):
                    stop = min(height, y + strip)
                    part = np.s_[top + y:top + stop, left:right]
                    uv = np.meshgrid((np.arange(width) + .5) / width, 1 - (np.arange(y, stop) + .5) / height)
                    if operand is not None:
                        if "mapping" in op:
                            b = _sample(operand, _transform(uv, op["mapping"]), op["mapping"]["wrap"])
                        elif (width, height) == (SIZE, SIZE):
                            b = operand
                        else:
                            b = _sample(operand, uv, "clip")
                        if "levels" in op:
                            b = curve(op["levels"], b)
                    if kind == "displace":
                        coord = tuple(axis - step * (b - .5) for axis, step in zip(uv, op["distance"], strict=True))
                    elif kind == "transform":
                        coord = _transform(uv, op)
                    elif kind == "straighten":
                        coord = path.straighten(uv)
                    elif kind == "bend":
                        coord = path.bend(uv)
                    average = _footprint(coord, path, width, height) if shrink else None
                    for key in keys:
                        a = values[key][part]
                        if kind == "blend":
                            result = _blend(a, b, op["mode"])
                            a[:] = a + (result - a) * op["opacity"] if "opacity" in op else result
                        elif kind == "remap":
                            a[:] = curve(op["levels"], a)
                        elif resample:
                            a[:] = average(inputs[key]) if shrink else _sample(inputs[key], coord, "clip" if kind == "bend" else op["wrap"])
                        else:
                            raise AssertionError(kind)
                    if alpha is not None:
                        opacity = values["alpha"][part]
                        for key in keys:
                            if key != "alpha":
                                channel = values[key][part]
                                np.divide(channel, opacity, out=channel, where=opacity > 0)
                                channel[opacity <= 0] = 0
                                np.clip(channel, 0, 1, out=channel)


def _stack(m, seed, sources=None, along=None):
    """Bake once, keeping floating-point channels until PNG encoding. No intermediate textures at play time."""
    fields = _raw(m["base"], seed, sources, along)
    # Some patterns start several channels with the same array. Subsequent writes must be independent.
    values = {key: np.array(data, dtype=float, copy=True)
              for key, data in zip(("value", "reveal", "relief"), fields, strict=True)}
    _operate(values, m["operations"], seed, sources, along)
    return values["value"], values["reveal"], values["relief"]


# Share a budget across image operations. Only the baked pixels and the input digests are kept.
_patterns = MemoryCache(64 * 1024 * 1024)


def _sources(sources):
    return tuple((name, digest(url)) for name, url in sources)


@_patterns.memoize(lambda raw, seed, sources=(), along=None: (digest(raw), seed, _sources(sources), along))
def _mask_png(raw: str, seed: int, sources=(), along=None) -> bytes:
    m = json.loads(raw)
    v, order, height = _stack(m, seed, dict(sources), along) if m["type"] == "stack" else _raw(m, seed)
    return _pattern_png(v, order, height)


def surface_png(source, channels):
    """Keep the selected linear glTF channels, independent of the source alpha.
    A scalar override replaces just that channel. One is the identity factor."""
    return _surface_png(source["url"], tuple(channels), const("size.effect_texture"))


@_patterns.memoize(lambda url, channels, limit: (digest(url), channels, limit))
def _surface_png(url, channels, limit):
    with open_texture(base64.b64decode(url.removeprefix(DATA_URL), validate=True), ["PNG"]) as original:
        data = original.convert("RGB")
    if max(data.size) > limit:
        data.thumbnail((limit, limit), Image.Resampling.BILINEAR)
    white = Image.new("L", data.size, 255)
    result = Image.merge("RGBA", (*(data.getchannel(c) if c in channels else white for c in "RGB"), white))
    out = io.BytesIO()
    result.save(out, "PNG")
    return out.getvalue()


def albedo_png(surface):
    if "url" in surface:
        return _image_mask(surface["url"], None, (1, 1), const("size.effect_texture"), True, tuple(surface.get("cutout", ())))
    # The glTF baseColorFactor is linear, and stays in the float LUT even for dark colours.
    return _png(np.ones((1, 1, 4)))


def mask_png(mask: dict, seed: int, textures: dict, *, along=None) -> bytes:
    """`along`: a picture is laid along a ribbon, its left border at the start, with its upper border on that side of the ribbon: 0 is
    where the pattern has its left border, 1 its right one."""
    from .schema import texture_inputs

    names = sorted({item["texture"] for item in texture_inputs(mask) if item["type"] == "pixels"})
    sources = tuple((key, textures[key]["url"]) for key in names)
    if mask["type"] == "image":
        entry = textures[mask["texture"]]
        filters = (json.dumps(mask["operations"], sort_keys=True), seed, sources) if mask.get("operations") else ()
        return _image_mask(entry["url"], along, tuple(mask["grid"]), const("size.effect_texture"),
                           entry.get("rgba", False), filters=filters)
    return _mask_png(json.dumps(mask, sort_keys=True), seed, sources, along if names else None)


def _laid(image, side, columns, rows):
    """Every frame turned to run from the lower border, where a ribbon starts, to the upper one."""
    wide, high = image.size
    out = Image.new(image.mode, image.size)
    for row in range(rows):
        for column in range(columns):
            box = [round(v) for v in (wide * column / columns, high * row / rows, wide * (column + 1) / columns, high * (row + 1) / rows)]
            frame = image.crop(box)
            if side:
                frame = frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            out.paste(frame.transpose(Image.Transpose.ROTATE_90).resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS), box[:2])
    return out


def _picture_key(url, along, grid, maximum, colour=False, cutout=(), *, filters=()):
    if filters:
        operations, seed, sources = filters
        filters = digest(operations), seed, _sources(sources)
    return digest(url), along, grid, maximum, colour, cutout, filters


@_patterns.memoize(_picture_key)
def _image_mask(url: str, along: int | None, grid: tuple[int, int], maximum: int, colour: bool = False, cutout: tuple = (), *, filters=()) -> bytes:
    with Image.open(io.BytesIO(base64.b64decode(url.removeprefix(DATA_URL)))) as im:
        side = max(SIZE, 2 * max(grid), min(maximum, max(im.size)))
        # Filtering across a tile boundary mixes different moments. Resample each cell on its own.
        image = im.convert("RGBA")
        if grid != (1, 1) and image.size != (side, side):
            cols, rows = grid
            if image.width < cols or image.height < rows:
                from .schema import SpecError
                raise SpecError("look.mask.grid", f"序列图 {image.width} × {image.height} 像素，放不下 {cols} × {rows} 帧")
            out = Image.new("RGBA", (side, side))
            for r in range(rows):
                for c in range(cols):
                    x, y, right, bottom = (round(v) for v in (side*c/cols, side*r/rows, side*(c+1)/cols, side*(r+1)/rows))
                    tile = image.crop((round(image.width*c/cols), round(image.height*r/rows), round(image.width*(c+1)/cols), round(image.height*(r+1)/rows)))
                    out.paste(tile.resize((right-x, bottom-y), Image.Resampling.LANCZOS), (x, y))
            image = out
        elif image.size != (side, side):
            # glTF tests alpha after filtering the straight colour channels. Interpolating
            # premultiplied edges or using a ringing kernel would tint hard cutouts.
            if cutout:
                picture = image.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)
                picture.putalpha(image.getchannel("A").resize((side, side), Image.Resampling.BILINEAR))
                image = picture
            else:
                image = image.resize((side, side), Image.Resampling.LANCZOS)
        rgba = np.asarray(image if along is None else _laid(image, along, *grid), np.float32) / 255
    if filters:
        raw, seed, sources = filters
        fields = {name: rgba[..., k] for k, name in enumerate(("red", "green", "blue", "alpha"))}
        _operate(fields, json.loads(raw), seed, dict(sources), along, grid)
    if colour:
        # Interpolate premultiplied colours on the GPU, including mip, frame and
        # projection blends. A transparent pixel never tints an adjacent edge.
        if cutout:
            # Threshold after resizing. Filtering a binary image first reintroduces translucent pixels.
            factor, cutoff = cutout
            rgba[..., 3] = rgba[..., 3] * factor >= cutoff
        rgba[..., :3] = from_srgb(rgba[..., :3]) * rgba[..., 3:4]
        return _png(rgba)
    v = _brightness(rgba)
    c = np.abs((np.arange(side) + 0.5) / side * 2 - 1)
    return _pattern_png(v, np.clip(np.hypot(c[None], c[:, None]), 0, 1), v)


def _brightness(rgba):
    return (rgba[..., :3] @ [0.2126, 0.7152, 0.0722]) * rgba[..., 3]


def _bands(sample, rgba):
    """Decode channel values as sampled by the player, still in 0..255 units."""
    alpha = sample[..., 3]
    if rgba:
        return {"rgb": sample[..., :3], "value": alpha}
    return {"value": np.maximum(sample[..., 0], alpha.astype(np.float32) / FAINT),
            "reveal": sample[..., 1], "relief": sample[..., 2]}


def _seams(tile, rgba):
    """Read narrow strips at source resolution. No acceptance threshold or full-size float buffers."""
    w, h = tile.size
    report = {}
    for axis, first, last in (("u", (0, 0, 1, h), (w - 1, 0, w, h)), ("v", (0, 0, w, 1), (0, h - 1, w, h))):
        a = _bands(np.asarray(tile.crop(first)), rgba)
        b = _bands(np.asarray(tile.crop(last)), rgba)
        for name, band in a.items():
            jump = np.abs(band.astype(np.float32) - b[name]) / 255
            report.setdefault(name, {})[axis] = {"mean": float(jump.mean()), "peak": float(jump.max())}
    return report


def _pattern_report(png, rgba, cols, rows, cell):
    """One original cell before UV animation. Top: one period. Bottom: two periods on each axis."""
    with Image.open(io.BytesIO(png)) as atlas:
        y, x = divmod(cell, cols)
        box = (round(atlas.width*x/cols), round(atlas.height*y/rows),
               round(atlas.width*(x+1)/cols), round(atlas.height*(y+1)/rows))
        if min(box[2] - box[0], box[3] - box[1]) < 1:
            from ..formats import SpecError
            raise SpecError("patterns", "序列图中这一格没有像素")
        tile = atlas if cols * rows == 1 else atlas.crop(box)
        size = tile.size
        report = _seams(tile, rgba)
        # These are four independent data channels. Resizing an RGBA image directly
        # would make coverage affect the other three channels a second time.
        sample = np.stack([np.asarray(tile.getchannel(ch).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
                           for ch in "RGBA"], axis=-1)
    bands = _bands(sample, rgba)
    columns = []
    if rgba:
        # PNG holds the same premultiplied linear-light RGB that the player filters.
        rgb = bands.pop("rgb").astype(np.float32) / np.maximum(bands["value"][..., None], 1)
        srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
        ink = np.dstack((np.rint(np.clip(srgb, 0, 1) * 255).astype("u1"), bands["value"]))
        columns.append(("rgb", Image.fromarray(ink)))
    columns.extend((name, Image.fromarray(np.rint(channel).astype("u1")).convert("RGBA"))
                   for name, channel in bands.items())
    sheet = Image.new("RGBA", (SIZE * len(columns), SIZE * 2))
    for i, (_, block) in enumerate(columns):
        sheet.paste(block, (SIZE * i, 0))
        half = block.resize((SIZE // 2, SIZE // 2), Image.Resampling.BILINEAR)
        for row in range(2):
            for col in range(2):
                sheet.paste(half, (SIZE * i + col * half.width, SIZE + row * half.height))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return dict(columns=[name for name, _ in columns], size=list(size), seams=report), buf.getvalue()


def _path_reports(mask, size):
    """Coverage at each independent operation, before further mapping, clipping or blending."""
    w, h = size
    strip = max(1, SIZE * SIZE // w)
    for index, row in enumerate(mask.get("operations", ())):
        op = row["apply"]
        if row.get("bypass") or op["type"] not in ("bend", "straighten"):
            continue
        path = _PathUV(op, w / h)
        hit = np.zeros((h, w), np.uint8)
        for y in range(0, h, strip):
            stop = min(h, y + strip)
            uv = np.meshgrid((np.arange(w) + .5) / w, 1 - (np.arange(y, stop) + .5) / h)
            path.bend(uv, coverage=hit[y:stop])
        # Keep the real cell aspect, and retain one byte per location even in large atlases.
        image = Image.fromarray(hit)
        image.putpalette([15, 18, 24, 153, 174, 193, 255, 151, 47])
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        yield dict(index=index, covered=int(np.count_nonzero(hit)), overlaps=int(np.count_nonzero(hit == 2))), buf.getvalue()


def patterns(compiled, queries, *, graph, pending=None):
    """Inspect exactly the packed pictures used by this layer. A multi-material mesh can use several."""
    from ..formats import SpecError, keys_of

    if not isinstance(queries, list):
        raise SpecError("patterns", "需要图案检查列表")
    layers = {layer["id"]: layer for layer in graph["layers"]}
    for i, query in enumerate(queries):
        path = f"patterns[{i}]"
        keys_of(query, ("layer", "cell"), ("layer",), path)
        name, found = query["layer"], set()
        if not isinstance(name, str) or not name:
            raise SpecError(f"{path}.layer", "请指定图层编号")
        if pending and name in pending:
            raise SpecError(f"{path}.layer", f"这层贴图尚未完成，无法检查图案：{pending[name]}")
        for phase in compiled.header["phases"]:
            for draw in phase["draws"]:
                if draw["layer"] != name or not (look := draw.get("look")) or "mask" not in look:
                    continue
                key, rgba = look["mask"], look["rgba"]
                cols, rows = look["sheet"][:2]
                identity = (key, rgba, cols, rows)
                if identity in found:
                    continue
                found.add(identity)
                cell = query.get("cell", 0 if cols * rows == 1 else None)
                if type(cell) is not int or not 0 <= cell < cols * rows:
                    raise SpecError(f"{path}.cell", f"请指定图案的格号，范围为 0 到 {cols * rows - 1}，从左上角逐行计数")
                facts, png = _pattern_report(compiled.images[key], rgba, cols, rows, cell)
                paths = _path_reports(layers[name]["look"]["mask"], facts["size"])
                yield dict(layer=name, cell=cell, mask=key, **facts), png, paths
        if not found:
            raise SpecError(f"{path}.layer", f"没有为图层 {name} 绘制图案，请核对图层编号、类型和可见性")


def check_texture(entry, path):
    from .schema import SpecError, TEXTURE, check_reference

    if not isinstance(entry, dict) or set(entry) - {"url", *TEXTURE} or "url" not in entry:
        raise SpecError(path, "贴图需要 url，可带 textureId、prompt、rgba 和 reference")
    if "rgba" in entry and type(entry["rgba"]) is not bool:
        raise SpecError(f"{path}.rgba", "需要布尔值")
    if entry.get("reference") is not None:
        check_reference(entry["reference"], f"{path}.reference")
    url = entry["url"]
    if not isinstance(url, str) or not url.startswith(DATA_URL) or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", url[len(DATA_URL):]):
        raise SpecError(f"{path}.url", "需要内嵌的 PNG 图片")
    _verify_image(url, path)


@_patterns.memoize(lambda url, path: digest(url))
def _verify_image(url, path):
    from .schema import SpecError

    try:
        with open_picture(io.BytesIO(base64.b64decode(url[len(DATA_URL):], validate=True)), ["PNG"]) as im:
            im.load()
    except Problem as exc:
        raise SpecError(f"{path}.url", str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise SpecError(f"{path}.url", "图片无法读取") from exc


@functools.lru_cache(maxsize=1)
def lattice_png() -> bytes:
    """Random 32x32x32 lattice with four channels for gas detail: columns are z * 32 + x, rows are channel * 32 + y."""
    gen = np.random.default_rng(7197)
    a = gen.integers(0, 256, (4, 32, 32, 32), dtype=np.uint8)  # channel, y, z, x
    out = io.BytesIO()
    Image.fromarray(a.reshape(128, 1024), "L").save(out, "PNG")
    return out.getvalue()
