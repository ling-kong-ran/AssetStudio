"""Animation atlases shared by the workshop, engine packages and sampler.

The offline builder writes straight-alpha, uncoloured data.  Shape names
are internal keys, never disk paths from the client.
"""

from __future__ import annotations

import io
import base64
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "public" / "vfx" / "flow"
SHAPES = frozenset("flame coil bolt mist beam comet wave ice blade flare crack streak".split())


def available(layer):
    return layer["shape"] in SHAPES and not layer.get("texture")


def orientations(layer, index, count):
    """Distribute upright smoke, flame and ice through the depth of the volume."""
    if layer["motion"] not in (
        "billow",
        "updraft",
        "wisp",
        "plume",
        "eruption",
        "burn",
    ):
        return {}
    if layer["motion"] == "burn" and count == 1:
        return {"azimuth": [0.24 if index % 2 else -0.24]}
    return {
        "azimuth": [
            ((i * 2.399963 + index * 1.73) % math.pi - math.pi / 2) * 0.73
            for i in range(count)
        ]
    }


def tile(elapsed, index):
    # Keep integral cell transitions stable after integrating e.g. 0.25 turns.
    return math.floor((elapsed + index * 0.173) * 16 + 1e-9) % 16


@lru_cache(maxsize=12)
def raw(shape):
    if shape not in SHAPES:
        raise ValueError("未知动态材质")
    with Image.open(ROOT / f"{shape}.png") as image:
        if image.width != image.height or image.width % 4:
            raise ValueError("动态材质需要 4×4 帧图集")
        return image.convert("LA")


def crop(image, index):
    size = image.width // 4
    x, y = (index % 4) * size, (index // 4) * size
    return image.crop((x, y, x + size, y + size))


@lru_cache(maxsize=64)
def channels(color):
    """Use the same linear-light ramp as the live material, then encode sRGB."""
    data = [[], [], []]
    for k in range(256):
        h = k / 255
        t = min(1, max(0, (h - 0.66) / 0.34))
        white = 0.85 * t * t * (3 - 2 * t)
        for output, c in zip(data, color):
            v = min(1, max(0, c * (0.24 + 0.96 * h) * (1 - white) + white))
            srgb = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
            output.append(round(srgb * 255))
    return data


def colorize(image, color):
    gray, alpha = image.split()
    return Image.merge(
        "RGBA", (*[gray.point(table) for table in channels(tuple(color))], alpha)
    )


@lru_cache(maxsize=36)
def atlas(shape, color):
    image = colorize(raw(shape), color)
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def surface_at(layer, frame, rgb=False):
    cell = layer["cells"][frame]
    image = crop(raw(layer["shape"]), cell)
    return colorize(image, layer["color"]) if rgb else image.getchannel("A")


def opacity_at(layer, f):
    return layer["alpha"][f] if "alpha" in layer else layer["opacity"]


def poster(layer):
    """Core glTF has no standard material clock. Retain a lit key pose."""
    frames = layer["frames"]
    f = max(
        range(len(frames)),
        key=lambda i: opacity_at(layer, i) * sum(w * h for *_, w, h in frames[i]),
    )
    image = surface_at(layer, f, True)
    out = io.BytesIO()
    image.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")
