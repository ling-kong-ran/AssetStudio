"""Ambient particles of fire and smoke designs (embers, sparks, flash, dust): the same
formula as src/vfxAtmosphereParticles.ts, pinned by tests/vfx-atmosphere-golden.mjs. The
engine packages draw them as ordinary sprite layers whose positions the engine computes
from these lines (bridges/vfx effect.gd and StudioEffect.cs); Unreal gets the rows."""

import math

PER = {"embers": 4, "sparks": 5, "flash": 1, "dust": 67}
SIZE = {"embers": 0.061, "sparks": 0.6, "flash": 1.88, "dust": 1.0}


def role(layer, graph):
    return None if layer.get("texture") else layer.get("atmosphere")


def _hash(n):
    x = math.sin((n % 659) * 117.31) * 43758.57
    return x - math.floor(x)


def _smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def particle(kind, i, seed, clock, age, size):
    """Centre (3), direction of travel (3), half-extents across and along it (2), opacity
    and heat; see atmosphereParticle() in src/vfxAtmosphereParticles.ts."""
    ident = i + seed
    a, b = _hash(ident * 13.25 + 3), _hash(ident * 7.91)
    c, e = _hash(ident * 5.15), _hash(ident * 2.87 + 1)
    q = 2 * math.pi * c
    p, v, extent, fade, hot = [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.02, 0.02], 1.0, b
    if kind == "embers":
        s0 = a + clock * (1 if b < 0.6 else 2)
        s = s0 - math.floor(s0)
        angle = q + 1.2 * s + math.sin(9 * s + q) * 0.31
        reach = 0.12 + 0.17 * b + 0.28 * s
        p = [math.cos(angle) * reach, 0.08 + s * (0.58 + 0.77 * e), math.sin(angle) * reach]
        p[0] += 0.072 * math.sin(q + s * 12) + 0.13 * s * s
        v = [0.49 * math.cos(q + s * 12) + 0.24, 1.0, 0.43 * math.sin(angle)]
        fade = _smooth(0.03, 0.16, s) * (1 - _smooth(0.48, 0.98, s)) * (0.76 + 0.24 * math.sin(31 * s + q))
        hot = 1 - s
        extent = [(0.005 + 0.009 * b) * size, (0.011 + 0.042 * e * e) * size]
    elif kind == "sparks":
        s = max(0.0, age - a * 0.077)
        radius = 0.39 + 1.32 * b
        speed = 1 - math.exp(-5.1 * s)
        elevation = 0.07 + e * 1.48
        length = speed * radius * math.cos(elevation)
        p = [math.sin(q) * length, 0.17 + speed * radius * math.sin(elevation) - s * s * 2.32, math.cos(q) * length]
        k = radius * 5.1 * math.exp(-5.1 * s)
        v = [math.sin(q) * math.cos(elevation) * k, math.sin(elevation) * k - 4.64 * s, math.cos(q) * math.cos(elevation) * k]
        fade = _smooth(0, 0.015, s) * (1 - _smooth(0.2 + 0.28 * a, 0.59 + 0.33 * a, s)) * _smooth(0, 0.06, p[1])
        hot = 1 - s
        extent = [(0.005 + 0.009 * a) * size, (0.017 + 0.16 * b * b) * (0.16 + 0.84 * math.exp(-s * 6)) * size]
    elif kind == "flash":
        p = [0.0, 0.3, 0.0]
        fade = math.exp(-max(age, 0) * 22) if age >= 0 else 0.0
        extent = [1.5 * size, 1.0 * size]
        hot = 1.0
    else:
        s = max(0.0, age)
        radius = (1 - math.exp(-s * 6)) * (0.86 + 0.34 * b)
        p = [math.cos(q) * radius, 0.045 + 0.1 * e + 0.16 * s, math.sin(q) * radius]
        fade = _smooth(0, 0.08, s) * (1 - _smooth(0.21, 0.76, s)) * (0.26 + 0.26 * a)
        grow = size * math.sqrt(s + 0.02)
        extent = [(0.31 + 0.41 * b) * grow, (0.19 + 0.22 * e) * grow]
        hot = 1 - _smooth(0.03, 0.37, s)
    return [*p, *v, *extent, fade, hot]


def rows(kind, seed, clock, age, size, counts, capacity):
    """What the engines compute from the layer data (Godot _derived, Unity Derive): per
    frame and particle slot the quad (x, y, z, angle, width, length), the heading about
    the vertical (`azimuth`, turning the standing quad so its length follows the travel),
    opacity and heat. Slots past the frame's count have no size."""
    samples, azimuth, fades, hots = [], [], [], []
    for f in range(len(clock)):
        live = min(capacity, counts[f] * PER[kind])
        for i in range(capacity):
            if i >= live:
                samples.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                azimuth.append(0.0)
                fades.append(0.0)
                hots.append(0.0)
                continue
            x, y, z, vx, vy, vz, w, h, fade, hot = particle(kind, i, seed, clock[f], age[f], size[f])
            n = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
            vx, vy, vz = vx / n, vy / n, vz / n
            # Standing quad: length along (sin a cos az, -cos a, -sin a sin az).
            angle = math.atan2(math.sqrt(vx * vx + vz * vz), -vy)
            samples.append((x, y, z, angle, w, h))
            azimuth.append(math.atan2(-vz, vx))
            fades.append(fade)
            hots.append(hot)
    return {"samples": samples, "azimuth": azimuth, "fades": fades, "hots": hots}


def _png(size, alpha):
    from io import BytesIO

    from PIL import Image

    img = Image.new("RGBA", (size, size))
    pixels = []
    for y in range(size):
        for x in range(size):
            r = math.hypot((x + 0.5) / size - 0.5, (y + 0.5) / size - 0.5)
            pixels.append((255, 255, 255, round(255 * min(1.0, alpha(r)))))
    img.putdata(pixels)
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _dot(r):
    return 1 - _smooth(0.08, 0.5, r)


# The workshop's particle discs (vfxAtmosphere fragment), as pictures for the engines.
PICTURES = {
    "atmo_dot": lambda: _png(64, _dot),
    "atmo_dust": lambda: _png(64, lambda r: _dot(r) ** 2),
    "atmo_flash": lambda: _png(128, lambda r: (math.exp(-r * 10) + math.exp(-r * 22)) * (1 - _smooth(0.3, 0.5, r))),
}
