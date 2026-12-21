"""Shared coverage rasterizer for planning checks and Niagara ground layers."""

import base64
import io
from functools import lru_cache
from math import ceil, cos, sin, sqrt

from PIL import Image, ImageChops, ImageStat

from .vfx_design import textures, sample
from .vfx_flow import opacity_at, surface_at


@lru_cache(maxsize=8)
def coverage(shape, texture=None):
    with Image.open(
        io.BytesIO(base64.b64decode((texture or textures()[shape]).split(",")[1]))
    ) as sprite:
        return sprite.convert("RGBA").getchannel("A")


def render(layer, f, size, scale, *, sampled_at=None, rgb=False):
    index = f if sampled_at is None else sampled_at
    if "cells" in layer:
        mask = surface_at(layer, index, rgb)
    else:
        mask = coverage(layer["shape"], layer.get("texture"))
        if rgb:
            raise ValueError("RGB rendering requires a coloured flow atlas")
    p = layer["samples"]
    tile = Image.new("RGBA" if rgb else "L", (size, size))
    for i in range(layer["count"]):
        index = (f * layer["count"] + i) * 6
        x, y, z, yaw, w, h = p[index : index + 6]
        if layer.get("vertical"):
            z = 0.80 - y
        if w * scale < 0.45 or h * scale < 0.45:
            continue
        cx, cy = size / 2 + x * scale, size / 2 + z * scale
        box = ceil(0.5 * sqrt(w * w + h * h) * scale) + 1
        left, top = max(0, int(cx) - box), max(0, int(cy) - box)
        if left >= size or top >= size:
            continue
        area = (left, top, min(size, left + 2 * box + 1), min(size, top + 2 * box + 1))
        c, s = cos(yaw), sin(yaw)
        # Front projection of a world-Y rotation compresses the entire X axis.
        sx = 1
        if "azimuth" in layer:
            angles = layer["azimuth"]
            if len(angles) > layer["count"]:
                # The velocity-aligned billboard faces the camera. Its long
                # axis foreshortens in projection but never loses the core.
                offset = (f if sampled_at is None else sampled_at) * layer["count"] + i
                s *= cos(angles[offset])
                length = sqrt(s * s + c * c)
                h = w + (h - w) * length
                c, s = (c / length, s / length) if length > 1e-6 else (1, 0)
            else:
                sx = 1 / cos(angles[i])
        a, b = mask.width / (scale * w), mask.height / (scale * h)
        affine = (
            a * c * sx,
            -a * s,
            mask.width / 2 + a * (c * sx * (left - cx) - s * (top - cy)),
            b * s * sx,
            b * c,
            mask.height / 2 + b * (s * sx * (left - cx) + c * (top - cy)),
        )
        stamp = mask.transform(
            (area[2] - left, area[3] - top),
            Image.Transform.AFFINE,
            affine,
            Image.Resampling.BILINEAR,
        )
        if rgb:
            tile.alpha_composite(stamp, (left, top))
        else:
            tile.paste(ImageChops.screen(tile.crop(area), stamp), area)
    return tile


def review(graph):
    """Measure actual occupied pixels rather than accepting a nonempty graph."""
    layers = list(sample(graph, [1.0, 1.0, 1.0]))
    for layer in layers:
        layer["count"] = len(layer["frames"][0])
    frames = graph["design"]["frames"]
    diagnostics = {
        layer["id"]: {
            "id": layer["id"],
            "shape": layer["shape"],
            "pixels": 0,
            "clips": False,
            "vertical": layer["vertical"],
        }
        for layer in layers
    }
    # A front projection misses escapes along Z. Check every visible sample in
    # three dimensions, retaining unclamped extents on hand-authored sources.
    for layer in layers:
        radius, height = 0, 0
        for f, row in enumerate(layer["frames"]):
            if opacity_at(layer, f) <= 0:
                continue
            for x, y, z, _, w, h in row:
                if w > 0 and h > 0:
                    radius = max(radius, x * x + z * z)
                    height = max(height, y)
        diagnostics[layer["id"]]["extent"] = {
            "radius": round(sqrt(radius), 5),
            "height": round(height, 5),
        }
    event = graph["design"].get("event", round(frames * 0.4))
    # A short pulse can fall between the fixed probes. Also check the
    # frame with the greatest projected area per component (at most ten).
    peaks = {
        max(
            range(frames),
            key=lambda f: (
                opacity_at(layer, f) * sum(p[4] * p[5] for p in layer["frames"][f])
            ),
        )
        for layer in layers
    }
    samples = []
    for f in sorted(
        {
            *peaks,
            0,
            round(frames * 0.10),
            round(frames * 0.22),
            event,
            min(frames - 1, event + 1),
            round(event + (frames - event) * 0.26),
            round(event + (frames - event) * 0.55),
            round(frames * 0.5),
            round(frames * 0.72),
            frames,
        }
    ):
        canvas = Image.new("L", (96, 96))
        for layer in layers:
            layer["samples"] = [v for p in layer["frames"][f] for v in p]
            stamp = render(layer, 0, 96, 40, sampled_at=f).point(
                lambda b: round(opacity_at(layer, f) * b)
            )
            d = diagnostics[layer["id"]]
            d["pixels"] = max(d["pixels"], sum(stamp.histogram()[12:]))
            bbox = stamp.getbbox()
            if bbox and (0 in bbox[:2] or 96 in bbox[2:]):
                d["clips"] = True
            canvas = ImageChops.screen(canvas, stamp)
        pixels = sum(canvas.histogram()[20:])
        samples.append((f, pixels, canvas))
    # A volume layer can be drawn as quads here yet be silent in the workshop and the
    # engines (vfx_volume.silent): report it as not seen.
    from . import vfx_volume

    for ident in vfx_volume.silent(graph):
        if ident in diagnostics:
            diagnostics[ident]["pixels"] = 0
            diagnostics[ident]["silent"] = True
    differences = [
        ImageStat.Stat(ImageChops.difference(a[2], b[2])).sum[0]
        for a, b in zip(samples, samples[1:])
    ]
    return dict(
        visiblePixels=max(pixels for _, pixels, _ in samples),
        changes=max(differences) > 100,
        seam=samples[0][2].tobytes() == samples[-1][2].tobytes(),
        frames=[dict(frame=f, pixels=pixels) for f, pixels, _ in samples],
        layers=len(layers),
        components=list(diagnostics.values()),
        missing=[
            layer["id"]
            for layer in graph["layers"]
            if layer["visible"] and not diagnostics.get(layer["id"], {}).get("pixels")
        ],
        instances=sum(layer["count"] for layer in layers),
    )
