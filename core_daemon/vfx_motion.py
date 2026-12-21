"""Motion families that can be composed with the ground components."""

import json
from math import pi, tau, cos, sin, sqrt, atan2
from pathlib import Path

CATALOG = json.loads(
    (Path(__file__).parent / "data" / "vfx_motion.json").read_text("utf8")
)
VERTICAL = set(CATALOG["vertical"])


def linear(a, b, x):
    if b <= a:
        return float(x >= b)
    return min(1, max(0, (x - a) / (b - a)))


def ease(a, b, x):
    u = linear(a, b, x)
    return u * u * (3 - 2 * u)


def move(
    layer, f, phase, i, n, t, e, spin, size, y, loop, x, z, width, length, delay, design
):
    """All coordinates are in radius units. Upright planes face the local +Z axis."""
    m = layer["motion"]
    shape = layer["shape"]
    a = tau * f
    j = phase * 2 - 1
    # Position, flight time and apparent scale use independent sequences.
    timing = (i * 0.754877666 + design["seed"] * 0.175) % 1
    age = (timing + e) % 1 if m in ("drift", "plume") else (phase + e) % 1
    angle = spin
    gain = (
        1
        if loop or design.get("surface") == "flow"
        else ease(0, 0.10, t) * (1 - ease(0.79, 1, t))
    )
    event = design.get("event", 0) / design["frames"]
    flash = ease(max(0, event - 0.055), event, t) * (
        1 - ease(event, min(1, event + 0.29), t)
    )
    if m == "stream":
        trail = 0 if n == 1 else i / (n - 1)
        v = e - 0.31 * trail
        # The emitter travels along a cubic-smooth arc. Trailing marks sample its history.
        q = tau * v if loop else pi * linear(0, 1, v)
        x = -0.87 * cos(q)
        y += 0.34 + 0.43 * sin(q)
        z = 0.34 * sin(q * 2)
        angle = atan2(-0.87 * sin(q), 0.43 * cos(q))
        if layer["layout"] == "scatter":
            y += 0.26 * j * trail
            z += 0.33 * sin(a * 13) * trail
        if not loop:
            gain *= ease(0, 0.07, v)
        gain *= (1 - 0.94 * trail) ** 0.85
        width, length = (0.66, 1.6) if shape in ("comet", "ice") else (1, 1)
        if (
            shape == "comet"
            and design.get("surface") == "flow"
            and not layer.get("texture")
        ):
            offset = 0.375 * length * size * gain
            x += sin(angle) * offset
            y -= cos(angle) * offset
    elif m == "hit":
        y += 0.32
        width, length = 1.25, 0.72
        gain *= flash
    elif m == "wave":
        # The ring expands at the layer's speed: e runs at speed x real time.
        rate = e / t if t > 0 else 1
        if abs(rate - 1) < 1e-9:
            rate = 1
        v = min(1, linear(event + 0.11 * f, 1, t) * rate)
        gain *= ease(0, 0.06, v) * (1 - ease(0.59, 1, v))
        width = length = 2.15 * (1 - (1 - v) ** 3)
    elif m == "flare":
        scattered = layer["layout"] == "scatter"
        if scattered:
            # Separate launch angle, impulse, lifetime and size. Scatter should
            # not look like a ring of identical spokes viewed from the front.
            a = tau * ((i * 0.381966 + 0.14 * sin(17 * i + design["seed"])) % 1)
        v = linear(event + 0.047 * phase, 1, t)
        if scattered:
            v = min(1, v / (0.57 + 0.43 * timing))
        d = (1 - (1 - v) ** 3) * (0.48 + 0.45 * phase)
        x = sin(a) * d
        y += 0.28 + cos(a) * d * 0.62 + 0.44 * v * (1 - v)
        # Each spoke leaves the face at its own depth, so the burst has volume.
        z = 0.14 * sin(a * 5) * v + d * 0.55 * sin(tau * timing)
        angle = -a
        width, length = (0.18, 0.18) if shape == "star" else (0.105, 0.45)
        if scattered:
            y += 0.28 * v - 0.62 * v * v
            z = d * 0.55 * sin(tau * timing)
            width *= 0.33 + 0.58 * timing
            length *= (0.36 + 0.9 * phase) * (1 - 0.55 * v)
        gain *= ease(0, 0.045, v) * (1 - ease(0.33, 0.87, v))
    elif m in ("fall", "splash"):
        wet = shape in ("drop", "wave")
        v = (timing + e * (3 if wet else 1)) % 1
        roof = design.get("roof")
        floor = (
            roof["height"]
            if roof and abs(x) < roof["width"] and abs(z) < roof["depth"]
            else 0
        )
        if m == "fall":
            x += 0.17 * (1 - v) if wet else 0.1 * sin(tau * v + phase * 5)
            y += (1 - v) * (1.75 - floor) + floor
            angle = 0.095 if wet else tau * (phase + v)
            width, length = (0.020, 0.21) if wet else (0.96, 0.96)
            gain *= 0.54 + 0.62 * ((i * 0.28693) % 1)
            gain *= ease(0, 0.06, v) * (1 - ease(0.89, 1, v))
        else:
            y += floor
            width = length = sqrt(v) * 2.5
            gain *= 1 - ease(0, 0.53, v)
    elif m == "burn":
        if layer["layout"] == "grid":
            x, z = 1.65 * (f - 0.5 + 0.5 / n), 0.12 * sin(3 * a)
        elif layer["layout"] == "radial":
            x, z = 0.73 * sin(a), -0.73 * cos(a)
        elif n > 1:
            x, z = 0.9 * (f - 0.5 + 0.5 / n), 0.18 * cos(a * 2)
        else:
            x, z = 0, 0
        width = 0.86 if n == 1 else 0.57
        length = (1.17 if n == 1 else 0.84 + 0.33 * phase) * (
            1 + 0.056 * sin(tau * (2 * e + phase))
        )
        y += length * size * 0.434
        angle = 0.062 * sin(tau * e + j * 4)
    elif m == "updraft":
        age = (e + timing) % 1
        dist = 0.12 + 0.16 * age
        x = dist * sin(a) + 0.24 * age + 0.073 * sin(tau * age + a)
        z = dist * cos(a)
        y += 0.21 + age * 1.17
        angle = 0.38 * j + 0.67 * age
        width = length = 0.46 + 0.83 * age
        gain *= sin(pi * age) ** 0.55
    elif m == "billow":
        smoke = shape == "mist"
        v = linear(event + phase * 0.047, 1, t)
        dist = (0.33 + 0.34 * phase) * (1 - (1 - v) ** 4)
        x, z = sin(a) * dist, cos(a) * dist
        y += (
            0.23
            + (0.12 + 0.49 * phase) * sin(v * pi * 0.84)
            + (0.47 * v if smoke else 0)
        )
        angle = -0.74 * sin(a) if not smoke else j * v
        width = length = (0.48 + 0.65 * phase) * (0.36 + 0.88 * ease(0, 0.43, v))
        gain *= ease(0, 0.12 if smoke else 0.046, v) * (
            1 - ease(0.62 if smoke else 0.26, 1 if smoke else 0.77, v)
        )
    elif m == "wisp":
        age = (phase + e * 2) % 1
        x = (0.27 * sin(a) + 0.085 * sin(9 * age + j)) * (1 - 0.64 * age)
        z = 0.22 * cos(a)
        y += 0.1 + 0.87 * age
        angle = 0.16 * sin(9 * age + j)
        width, length = (1, 1) if shape == "star" else (0.45, 0.93)
        gain *= sin(pi * age) ** 0.7
    elif m == "helix":
        a += spin + e * tau
        d = 0.16 + 0.5 * age
        x, z = d * sin(a), d * cos(a)
        y += 1.4 * age
        gain *= sin(pi * age)
        angle = -0.65
        width, length = 1, 1
    elif m == "front":
        if layer["layout"] != "grid":
            width = length = 1
        y += 0.76 - z * size * 0.65
        x *= size * 0.65
        z = 0
    elif m == "jet":
        y += 0.94
        width, length = 0.47 + 0.042 * sin(11 * tau * e), 2
        gain *= ease(0, event, t)
    elif m == "strike":
        x += j * 0.18  # keep the layout (radial, scatter) around the jitter
        y += 1.01
        width, length = 0.57, 1.93
        angle = j * 0.32 + 0.06 * sin(tau * 13 * e)
        gain *= min(
            1,
            flash
            + 0.56 * ease(0.02, event, t) * abs(sin(17 * pi * t + phase * 6)) ** 7,
        )
    elif m == "arc":
        if layer["layout"] == "radial":
            x, z = 0, 0.014 * j
        y += 0.51
        v = linear(0.03 + 0.1 * f, 0.78, t)
        angle = (-0.84 if i % 2 else 0.84) - (v - 0.5) * 1.12
        width, length = 0.66, 1.89
        gain *= sin(pi * v) ** 0.5
    elif m == "hail":
        v = linear(0, event if "event" in design else 1, t)
        x += -0.85 * (1 - v)
        y += 1.17 * (1 - v * v) + 0.53
        angle = 0.46
        width, length = 0.48, 1.42
        if (
            design.get("surface") == "flow"
            and shape == "comet"
            and not layer.get("texture")
        ):
            # The visible head lies 3/8 of a sprite above its centre.
            # Aim it along the tangent and land the head on the contact flash.
            angle = atan2(-0.85, -(0.83 + 1.51 * v))
            offset = 0.375 * length * size
            x += sin(angle) * offset
            y += -0.31 - cos(angle) * offset
        gain *= 1 - ease(event, min(1, event + 0.065), t)
    elif m in ("plume", "drift"):
        x += 0.15 * sin(tau * age)
        y += (0.42 if m == "plume" else 1.2) * age
        width, length = (1.8, 0.8) if m == "plume" else (1, 1)
        gain *= sin(pi * age) ** 0.72
        angle = 0.38 * j
    elif m == "orbit":
        width = length = 1 - 0.10 * cos(tau * e)
        y += 0.085 * i
        angle += pi * f
    elif m == "fracture":
        v = linear(event, 1, t)
        d = 0.46 * ease(0, 0.32, v)
        x, z = sin(a) * d, -cos(a) * d
        width, length = 0.28, 0.97
        angle = -a
        gain *= ease(0, 0.32, v) * (1 - ease(0.55, 1, v))
    elif m == "eruption":
        v = linear(event * 0.5 + phase * 0.12, 1, t)
        d = 0.43 + 0.21 * phase
        x, z = d * sin(a), -d * cos(a)
        y += 0.39 * ease(0, 0.23, v)
        angle = -0.5 * sin(a)
        width, length = 0.56, 0.93 + phase * 0.37
        gain *= ease(0, 0.23, v) * (1 - ease(0.68, 1, v))
    return x, max(0.008, y), z, angle, width * size * gain, length * size * gain
