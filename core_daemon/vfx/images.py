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

from ..references import open_picture
from ..store import Problem
from .curves import rng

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
    else:
        raise AssertionError(kind)
    return v, order, v


@functools.lru_cache(maxsize=96)
def _mask_png(raw: str, seed: int) -> bytes:
    m = json.loads(raw)
    v, order, height = _pattern(m, rng(seed, "mask", raw))
    return _pattern_png(v, order, height)


def mask_png(mask: dict, seed: int, textures: dict, *, along=None) -> bytes:
    """`along`: a picture is laid along a ribbon, its left border at the start, with its upper border on that side of the ribbon: 0 is
    where the pattern has its left border, 1 its right one."""
    if mask["type"] == "image":
        return _image_mask(textures[mask["texture"]]["url"], None if along is None else (along, *mask["grid"]))
    return _mask_png(json.dumps(mask, sort_keys=True), seed)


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


@functools.lru_cache(maxsize=32)
def _image_mask(url: str, along: tuple[int, int, int] | None) -> bytes:
    with Image.open(io.BytesIO(base64.b64decode(url.removeprefix(DATA_URL)))) as im:
        side = max(SIZE, min(2 * SIZE, max(im.size)))  # Flipbooks need the pixels.
        image = im.convert("RGBA").resize((side, side), Image.Resampling.LANCZOS)
        rgba = np.asarray(image if along is None else _laid(image, *along), float) / 255
    light = rgba[..., :3] @ [0.2126, 0.7152, 0.0722]
    # A picture with real transparency carries its outline there; otherwise its brightness is the pattern.
    v = light * rgba[..., 3]
    c = np.abs((np.arange(side) + 0.5) / side * 2 - 1)
    return _pattern_png(v, np.clip(np.hypot(c[None], c[:, None]), 0, 1), v)


def check_texture(entry, path):
    from .schema import SpecError, check_reference

    if not isinstance(entry, dict) or set(entry) - {"url", "textureId", "prompt", "reference"} or "url" not in entry:
        raise SpecError(path, "贴图需要 url，可带 textureId、prompt 和 reference")
    if entry.get("reference") is not None:
        check_reference(entry["reference"], f"{path}.reference")
    url = entry["url"]
    if not isinstance(url, str) or not url.startswith(DATA_URL) or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", url[len(DATA_URL):]):
        raise SpecError(f"{path}.url", "需要内嵌的 PNG 图片")
    _verify_image(hashlib.sha256(url.encode()).hexdigest(), url, path)


@functools.lru_cache(maxsize=64)
def _verify_image(_digest, url, path):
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
