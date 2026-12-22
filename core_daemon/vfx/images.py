"""Pictures of a design: parametric masks, the shared noise tile and the user's own textures.

A mask is RGBA: red is the pattern, green the order in which `reveal` uncovers it (0 first), blue the height for
relief, alpha the pattern times FAINT. A glow multiplies the pattern by up to 60, which makes the 256 steps of one channel
visible where it fades out, so the players take the larger of red and alpha / FAINT.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import io
import json
import re

import numpy as np
from PIL import Image

from .curves import rng

SIZE = 512
FAINT = 16
NOISE = 256
DATA_URL = "data:image/png;base64,"
MAX_TEXTURE = 3_000_000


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
        u = (np.arange(n) + 0.5) / n * count
        i = np.floor(u).astype(int)
        f = u - i
        return i % count, (i + 1) % count, f * f * f * (f * (f * 6 - 15) + 10)

    lattice = gen.random((along, cells))
    a, b, f = axis(cells)
    c, d, g = axis(along)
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


def _stroke(value, order, points, widths, orders, n, soft):
    """Rasterise a tapering polyline into the pattern (maximum) and the order it is uncovered in."""
    for (p, q), (wa, wb), (oa, ob) in zip(zip(points, points[1:]), zip(widths, widths[1:]), zip(orders, orders[1:])):
        reach = max(wa, wb) * (1 + soft * 6) + 2 / n
        lo = np.floor((np.minimum(p, q) - reach + 1) / 2 * n).astype(int).clip(0, n)
        hi = np.ceil((np.maximum(p, q) + reach + 1) / 2 * n).astype(int).clip(0, n)
        if (hi <= lo).any():
            continue
        gx = (np.arange(lo[0], hi[0]) + 0.5) / n * 2 - 1
        gy = (np.arange(lo[1], hi[1]) + 0.5) / n * 2 - 1
        x, y = np.meshgrid(gx, gy)
        d = q - p
        t = np.clip(((x - p[0]) * d[0] + (y - p[1]) * d[1]) / max(d @ d, 1e-12), 0, 1)
        away = np.hypot(x - p[0] - t * d[0], y - p[1] - t * d[1])
        w = wa + (wb - wa) * t
        body = 1 - _smooth(w * 0.55, w + 1.5 / n, away)
        halo = 0.45 * soft * np.exp(-(away / (w * 4 + 0.012)) ** 2)
        v = np.maximum(body, halo)
        view = value[lo[1]:hi[1], lo[0]:hi[0]]
        first = order[lo[1]:hi[1], lo[0]:hi[0]]
        better = v > view
        view[better] = v[better]
        first[better] = (oa + (ob - oa) * t)[better]


def _branches(gen, m, n):
    value, order = np.zeros((n, n)), np.ones((n, n))

    def grow(p, heading, length, width, birth, depth):
        steps = max(4, int(length * 18))
        # Lines that meet in the middle start thin, or many of them would only make a disc.
        root = 0.35 if depth == 2 else 1
        pts, ws, os_ = [p], [width * root], [birth]
        lean = 0.0
        for s in range(steps):
            # It turns off its course again and again, and always comes back to it.
            lean = lean * 0.35 + gen.normal() * m["wander"] * 0.62
            course = heading + lean
            p = p + np.array([np.cos(course), np.sin(course)]) * length / steps
            f = (s + 1) / steps
            pts.append(p)
            ws.append(width * min(1, root + 4 * f) * (1 - 0.88 * f))
            os_.append(birth + length * f)
            if depth and gen.random() < m["splits"] / steps and 0.08 < f < 0.85:
                side = 1 if gen.random() < 0.5 else -1
                grow(p, course + side * gen.uniform(0.45, 1.1), length * (1 - f) * gen.uniform(0.45, 0.95),
                     ws[-1] * 0.72, os_[-1], depth - 1)
        _stroke(value, order, np.array(pts), ws, os_, n, m["glow"])

    offset = gen.uniform(0, 2 * np.pi)
    for i in range(m["arms"]):
        angle = offset + 2 * np.pi * (i + gen.uniform(-0.3, 0.3) * m["wander"]) / m["arms"]
        grow(np.zeros(2), angle, gen.uniform(0.62, 0.95), m["width"], 0.0, 2)
    return value, np.clip(order, 0, 1), value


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
    elif kind == "rings":
        v = np.zeros_like(r)
        turn = (a / (2 * np.pi)) % 1
        soft = 0.004 + 0.03 * m["softness"]
        for line in m["lines"]:
            band = 1 - _smooth(line["width"] / 2, line["width"] / 2 + soft, np.abs(r - line["radius"]))
            if line["segments"]:
                f = np.abs((turn * line["segments"]) % 1 - 0.5) * 2
                arc = soft * line["segments"] / max(line["radius"], 0.03) / np.pi
                band *= 1 - _smooth(line["fill"] - arc, line["fill"] + 1e-6, f)
            v = np.maximum(v, band)
        if m["spokes"]:
            f = np.abs((turn * m["spokes"] + 0.5) % 1 - 0.5) * 2 * np.pi * r / m["spokes"]
            radii = [line["radius"] for line in m["lines"]]
            inside = (r > min(radii)) & (r < max(radii))
            v = np.maximum(v, (1 - _smooth(0.004, 0.004 + soft, f)) * inside)
    elif kind == "rays":
        v = np.exp(-(r / max(0.02, 0.55 * m["core"])) ** 2) if m["core"] else np.zeros_like(r)
        for i in range(m["count"]):
            angle = 2 * np.pi * (i + gen.uniform(-0.45, 0.45) * m["variation"]) / m["count"]
            size = 1 - m["variation"] * gen.uniform(0, 0.75)
            d = np.angle(np.exp(1j * (a - angle)))
            w = np.pi / m["count"] * m["width"]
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
        soft = m["softness"] * 0.5
        v = 1 - _smooth(1 - soft, 1.0, q)
        if m["hollow"]:
            v *= _smooth(m["hollow"] - soft, m["hollow"], q)
        order = np.clip(q, 0, 1)
    elif kind == "branches":
        return _branches(gen, m, SIZE)
    elif kind == "cells":
        gap, ids = _cells(gen, SIZE, m["count"], m["irregular"], False)
        line = 1 - _smooth(m["width"] / 2, m["width"] / 2 + 0.05, gap)
        v = line if m["invert"] else 1 - line
        centre = np.array([order[ids == i].mean() if (ids == i).any() else 1 for i in range(ids.max() + 1)])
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
    else:
        raise AssertionError(kind)
    return v, order, v


@functools.lru_cache(maxsize=96)
def _mask_png(raw: str, seed: int) -> bytes:
    m = json.loads(raw)
    v, order, height = _pattern(m, rng(seed, "mask", raw))
    return _pattern_png(v, order, height)


def mask_png(mask: dict, seed: int, textures: dict, *, square=True) -> bytes:
    if mask["type"] == "image":
        return _image_mask(textures[mask["texture"]]["url"], square)
    return _mask_png(json.dumps(mask, sort_keys=True), seed)


@functools.lru_cache(maxsize=32)
def _image_mask(url: str, square: bool) -> bytes:
    with Image.open(io.BytesIO(base64.b64decode(url.removeprefix(DATA_URL)))) as im:
        side = max(SIZE, min(2 * SIZE, max(im.size)))  # Flipbooks need the pixels.
        rgba = np.asarray(im.convert("RGBA").resize((side, side), Image.Resampling.LANCZOS), float) / 255
    light = rgba[..., :3] @ [0.2126, 0.7152, 0.0722]
    # A picture with real transparency carries its outline there; otherwise its brightness is the pattern.
    v = light * rgba[..., 3]
    c = np.abs((np.arange(side) + 0.5) / side * 2 - 1)
    return _pattern_png(v, np.clip(np.hypot(c[None], c[:, None]), 0, 1), v)


def check_texture(entry, path):
    from .schema import SpecError

    if not isinstance(entry, dict) or set(entry) - {"url", "textureId", "prompt"} or "url" not in entry:
        raise SpecError(path, "贴图需要 url，可带 textureId 和 prompt")
    url = entry["url"]
    if not isinstance(url, str) or not url.startswith(DATA_URL) or len(url) > MAX_TEXTURE or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", url[len(DATA_URL):]):
        raise SpecError(f"{path}.url", "需要内嵌的 PNG 图片")
    _verify_image(hashlib.sha256(url.encode()).hexdigest(), url, path)


@functools.lru_cache(maxsize=64)
def _verify_image(_digest, url, path):
    from .schema import SpecError

    try:
        with Image.open(io.BytesIO(base64.b64decode(url[len(DATA_URL):], validate=True)), formats=["PNG"]) as im:
            if max(im.size) > 2048:
                raise SpecError(path, "贴图最大边长为 2048")
            im.load()
    except (OSError, ValueError) as exc:
        if isinstance(exc, SpecError):
            raise
        raise SpecError(f"{path}.url", "图片无法读取") from exc


@functools.lru_cache(maxsize=1)
def lattice_png() -> bytes:
    """Random 32x32x32 lattice with four channels for gas detail: columns are z * 32 + x, rows are channel * 32 + y."""
    gen = np.random.default_rng(7197)
    a = gen.integers(0, 256, (4, 32, 32, 32), dtype=np.uint8)  # channel, y, z, x
    out = io.BytesIO()
    Image.fromarray(a.reshape(128, 1024), "L").save(out, "PNG")
    return out.getvalue()
