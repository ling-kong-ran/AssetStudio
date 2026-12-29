"""Multi-resolution, periodic material detail and bounded image encoding.

Each additional octave samples explicit microstructure at the native texel
spacing. The four subpixels of a base-colour texel sum to exactly 4 times
its value. Box filtering a source page therefore reproduces its preview,
without keeping full-size maps resident while working on the geometry.
"""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .surface_program import TILE_SAMPLES


def _refine(field, delta_x, delta_y, *, halo=False):
    """Conservative periodic 2D subdivision with bounded slopes at gamut edges."""
    # Centred linear reconstruction at +/- a quarter texel from the parent.
    raw = field.astype(np.int16)
    if halo:
        src = raw[1:-1]
        slope = raw[2:] - raw[:-2]
    else:
        src = raw
        slope = np.roll(src, -1, 0) - np.roll(src, 1, 0)
    h, w = src.shape
    # A strong delta has to stay within the 16 bits; what is more than a pixel can show is cut off below.
    dx = np.rint((np.roll(src, -1, 1) - np.roll(src, 1, 1)) * 0.125 + np.clip(delta_x, -9999, 9999)).astype(np.int16)
    dy = np.rint(slope * 0.125 + np.clip(delta_y, -9999, 9999)).astype(np.int16)
    room = np.minimum(src, 255 - src)
    a = np.clip(dx + dy, -room, room)
    b = np.clip(dx - dy, -room, room)
    out = np.empty((h * 2, w * 2), np.uint8)
    out[0::2, 0::2] = src - a
    out[0::2, 1::2] = src + b
    out[1::2, 0::2] = src - b
    out[1::2, 1::2] = src + a
    return out


def _next(layers, surface, variation, check):
    value, gloss, height = surface.get("micro", (0, 0, 0))
    base, orm, normal = layers
    n = len(base)
    k = variation * (TILE_SAMPLES / n) ** 0.2
    grain = None
    if k and (value or gloss or height):
        rng = np.random.default_rng([surface.get("seed", 0), n])
        grain = rng.standard_normal((n, n), dtype=np.float32)
    # The retained components of each wavelet point in tangent U and V.
    # Keep one periodic height field. Process full-width strips with a
    # one-texel halo instead of allocating six page-sized slope planes.
    # Compute tone on the whole octave so no band has its own exposure.
    color, packed, normals = (np.empty((2 * n, 2 * n, 3), np.uint8) for _ in range(3))
    tones = [float(base[..., c].mean()) * value * 0.28 for c in range(3)]
    strength = height * 9.0
    step = min(n, max(16, 131072 // n))
    for a in range(0, n, step):
        check()
        b = min(a + step, n)
        indices = np.arange(a - 1, b + 1) % n
        rows = slice(a * 2, b * 2)
        x = y = 0.0
        if grain is not None:
            x = (np.roll(grain[a:b], 1, 1) - grain[a:b]) * (0.5 * k)
            y = (grain[indices[:-2]] - grain[a:b]) * (0.5 * k)
        for c, tone in enumerate(tones):
            color[rows, :, c] = _refine(base[indices, :, c], x * tone, y * tone, halo=True)
        packed[rows, :, 0] = 255
        packed[rows, :, 1] = _refine(orm[indices, :, 1], -x * (42 * gloss), -y * (42 * gloss), halo=True)
        packed[rows, :, 2] = _refine(orm[indices, :, 2], 0.0, 0.0, halo=True)
        # Normal convention is glTF +Y. All channels use the same micro-height.
        u = _refine(normal[indices, :, 0], x * strength, y * 0.32 * strength, halo=True)
        v = _refine(normal[indices, :, 1], -x * 0.32 * strength, -y * strength, halo=True)
        length2 = np.square(u.astype(np.float32) - 127.5) + np.square(v.astype(np.float32) - 127.5)
        normals[rows, :, 0] = u
        normals[rows, :, 1] = v
        normals[rows, :, 2] = np.minimum(255, 128 + np.sqrt(np.maximum(0, 127.5**2 - length2)))
    return color, packed, normals


def render(params, side, *, check=lambda: None):
    from .solid_surfaces import finish_maps

    if type(side) is not int or side not in (512, 1024, 2048, 4096, 8192):
        raise ValueError("invalid native surface size")
    color, rough, metal, surface, _, _, variation = params
    root = finish_maps(color, rough, metal, surface, variation, TILE_SAMPLES)
    layers = tuple(np.asarray(Image.open(BytesIO(data))) for data in root)
    while len(layers[0]) < side:
        check()
        layers = _next(layers, surface, variation, check)
    return layers


def encode(rgb):
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("PNG compression failed")
    return bytes(data)


def reduce_base(pixels, side):
    if pixels.ndim != 3 or pixels.shape[0] != pixels.shape[1] or pixels.shape[0] < side or pixels.shape[0] % side:
        raise ValueError("invalid mip dimensions")
    return cv2.resize(pixels, (side, side), interpolation=cv2.INTER_AREA)
