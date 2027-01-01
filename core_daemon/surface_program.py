"""Compile agent-authored, periodic surface fields. No asset or finish names are inputs.

The same continuous fields drive colour, microsurface response and relief.
An unmodulated material stays uniform at every mip level. An absent optical
or weathering term contributes nothing.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import re

import cv2
import numpy as np

FIELDS = {"layers", "seed", "micro", "edge", "contact", "transmission", "volume", "clearcoat"}
OPERATORS = ("noise", "wave", "ridge", "cells")
TILE_SAMPLES = 256  # size of the source field refined by surface_detail.render
MAX_CYCLES = TILE_SAMPLES // 2
LAYER_FORMAT = (
    "layers is an array of [op,u,v,tone,roughDelta,relief,warp?,metalDelta?] rows added on a repeating tile. "
    f"op is one of {', '.join(OPERATORS)}. wave is a sine, ridge a periodic peak, cells irregular cell borders. "
    "u,v are signed integer periods per tile in "
    f"[-{MAX_CYCLES},{MAX_CYCLES}], never both zero. The source tile has {TILE_SAMPLES} samples per side "
    "and a period needs two samples. tone changes the sRGB colour relative to itself (number or RGB triple). "
    "roughDelta and metalDelta in [-1,1] add to roughness and metallic. "
    "relief is height in source texels. Adjacent height differences times variation tilt the tangent-space "
    "normal. Shorter periods can increase that tilt at the same relief. warp is displacement in cycles, zero or greater."
)
ANY = 1.0e6  # for strengths without an end of their own: finite, and nothing overflows
VECTOR_LIMITS = {
    "edge": ((0, 1), (-1, 1), (-1, 1)),
    "contact": ((0, 1), (-1, 1), (-1, 1)),
    "micro": ((0, ANY),) * 3,
    "clearcoat": ((0, 1), (0, 1)),
    "transmission": ((0, 1), (1, 4)),
}
VECTOR_FORMAT = (
    "edge and contact are separate arrays, each exactly [strength,roughDelta,metalDelta]. "
    "Strength is in [0,1]. Only the two deltas are signed, each in [-1,1]. "
    "edge uses exposed convex edges and contact uses surface occlusion. "
    "micro is [tone,roughnessVariation,relief], all nonnegative. "
    "clearcoat is [amount,roughness] in [0,1]. transmission is [amount in 0..1,ior in 1..4]. "
    "Transmission replaces that share of the lit base colour by what is seen behind the surface, multiplied by the base colour and "
    "by the volume. Other transmissive surfaces are not seen through it. The review views have a dark grey studio behind the model, "
    "a game has its own scene there. Emission is added to all of it and depends on neither light nor background."
)


def _vector(raw, limits, key):
    if not isinstance(raw, list) or len(raw) != len(limits) or any(
        type(v) not in (int, float) or not lo <= v <= hi
        for v, (lo, hi) in zip(raw, limits, strict=True)
    ):
        ranges = ", ".join(f"{lo}..{hi}" for lo, hi in limits)
        raise ValueError(f"{key} must contain {len(limits)} numbers in order [{ranges}]")


def vector_errors(data):
    """Return each invalid independent array with its exact ordering and bounds."""
    errors = {}
    for name, limits in VECTOR_LIMITS.items():
        if name in data:
            try:
                _vector(data[name], limits, name)
            except ValueError as exc:
                errors[name] = str(exc)
    return errors


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("use explicit surface parameters or {} for a uniform finish, not a named preset")
    if unknown := data.keys() - FIELDS:
        raise ValueError(f"unknown surface fields {sorted(unknown, key=str)}")
    if "seed" in data:
        if type(data["seed"]) is not int or not 0 <= data["seed"] < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
    if errors := vector_errors(data):
        raise ValueError(" / ".join(errors.values()))
    if "volume" in data:
        v = data["volume"]
        if not isinstance(v, list) or len(v) != 3 or not isinstance(v[0], str) or not re.fullmatch(
            r"[0-9a-fA-F]{6}", v[0]
        ):
            raise ValueError("volume requires [attenuationRGB, attenuationDistanceM, thicknessM]")
        if not data.get("transmission", [0])[0]:
            raise ValueError("volume requires positive transmission")
        _vector(v[1:], [(.000001, 1.e6)] * 2, "volume distances")
    layers = data.get("layers", [])
    if not isinstance(layers, list):
        raise ValueError("layers must be a list of periodic fields")
    for i, row in enumerate(layers):
        if not isinstance(row, list) or not 6 <= len(row) <= 8 or row[0] not in OPERATORS:
            raise ValueError(f"layer {i} needs [noise|wave|ridge|cells, u, v, tone, roughness, relief, warp?, metal?]")
        if not any(row[1:3]) or any(type(k) is not int or abs(k) > MAX_CYCLES for k in row[1:3]):
            raise ValueError(f"layer {i} needs integer frequencies from -{MAX_CYCLES} to {MAX_CYCLES}, "
                             f"not both zero: a tile is {TILE_SAMPLES} samples wide, two for a period")
        tone = row[3] if isinstance(row[3], list) else [row[3]] * 3
        _vector(tone, [(-ANY, ANY)] * 3, f"layer {i} tone")
        _vector(row[4:], [(-1, 1), (-ANY, ANY), (0, ANY), (-1, 1)][:len(row)-4], f"layer {i} strengths")
    return data


def canonical(data):
    return json.dumps(validate(data), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _noise(rng, u, v, x, y):
    # One cycle still needs distinct samples. Zero means constant along that axis.
    x, y = (k * 2 if abs(k) == 1 else k for k in (x, y))
    w, h = max(1, abs(x)), max(1, abs(y))
    src = rng.standard_normal((h, w), dtype=np.float32)
    field = cv2.remap(src, u * x, v * y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    return (field - field.mean()) / max(.001, float(field.std()))


def _cells(rng, u, v, x, y):
    """Distance to a jittered cell boundary with periodic neighbours."""
    w, h = max(1, abs(x)), max(1, abs(y))
    sites = rng.random((h, w, 2), dtype=np.float32)
    a, b = u * x, v * y
    ix, iy = np.floor(a).astype(int), np.floor(b).astype(int)
    first = np.full(u.shape, np.inf, np.float32)
    second = first.copy()
    for j in range(-1, 2):
        for i in range(-1, 2):
            dx, dy = np.moveaxis(sites[(iy + j) % h, (ix + i) % w], -1, 0)
            dist = np.square((a - ix - i - dx) if x else 0.) + np.square((b - iy - j - dy) if y else 0.)
            if (not x and i) or (not y and j):
                continue
            second = np.minimum(second, np.maximum(first, dist))
            first = np.minimum(first, dist)
    gap = np.sqrt(second) - np.sqrt(first)
    return np.exp(-np.square(gap * 9.)).astype(np.float32)


@lru_cache(maxsize=12)
def fields(source, side):
    """Only base tiles use these planes. Native detail is evaluated in strips."""
    data = json.loads(source)
    rng = np.random.default_rng(data.get("seed", 0))
    v, u = np.indices((side, side), dtype=np.float32) / side
    tint = np.zeros((side, side, 3), np.float32)
    rough, height, metal = np.zeros((3, side, side), np.float32)
    for row in data.get("layers", ()):
        op, x, y, tone, gloss, bump, warp, alloy = [*row, *([0.] * (8 - len(row)))]
        a, b = u, v
        if warp:
            # Warp in cycles, so the seam remains continuous even at high frequencies.
            a = u + _noise(rng, u, v, 4, 3) * (warp / max(1, abs(x)))
            b = v + _noise(rng, u, v, 3, 4) * (warp / max(1, abs(y)))
        if op == "noise":
            signal = _noise(rng, a, b, x, y)
        elif op == "cells":
            signal = _cells(rng, a, b, x, y)
        else:
            phase = (2 * math.pi) * (a * x + b * y) + rng.uniform(-math.pi, math.pi)
            signal = np.sin(phase) if op == "wave" else np.exp(-np.square(6 * np.sin(.5 * phase)))
        tint += signal[..., None] * np.asarray(tone, dtype=np.float32)
        rough += signal * gloss
        height += signal * bump
        metal += signal * alloy
    return tint, rough, height, metal


def optics(surface):
    result = {}
    if "clearcoat" in surface:
        amount, rough = surface["clearcoat"]
        result["KHR_materials_clearcoat"] = {"clearcoatFactor": amount, "clearcoatRoughnessFactor": rough}
    if "transmission" in surface:
        amount, ior = surface["transmission"]
        if amount > 0:
            result["KHR_materials_transmission"] = {"transmissionFactor": amount}
            result["KHR_materials_ior"] = {"ior": ior}
    if "volume" in surface:
        color, distance, thickness = surface["volume"]
        result["KHR_materials_volume"] = {
            "thicknessFactor": thickness, "attenuationDistance": distance,
            "attenuationColor": (np.frombuffer(bytes.fromhex(color), np.uint8) / 255.).tolist(),
        }
    return result
