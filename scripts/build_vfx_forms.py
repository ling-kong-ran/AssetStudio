"""Compile original, analytic alpha masks into a shared, offline sprite library."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

y, x = np.mgrid[-1:1:512j, -1:1:512j]
r = np.hypot(x, y)
a = np.arctan2(y, x)
t = (1 - y) / 2


def ink(d, w=0.009):
    return np.exp(-np.square(d / w)) + 0.29 * np.exp(-np.square(d / (w * 3.4)))


def stroke(d, w=0.012):
    return ink(d, w) + 0.14 * np.exp(-np.square(d / (w * 10)))


def petal():
    u = x - 0.16 * np.sin(t * np.pi) ** 2
    width = 0.78 * np.sin(np.pi * t**1.46) ** 0.88
    edge = abs(u) - width
    vein = sum(
        ink(u - k * width * (0.3 + t), 0.017) for k in [-0.65, -0.37, 0, 0.37, 0.65]
    )
    fill = 0.11 + 0.45 * t**2 + 0.26 * np.sin(9 * t + 3 * u) ** 6 + 0.23 * vein
    return (
        (edge < 0) * fill + stroke(edge, 0.032) + 0.65 * ink(edge + 0.12, 0.013)
    ) * np.sin(t * np.pi) ** 0.28


def koi():
    # Forked tail, paired fins, crescent scales, eyes and two barbels.
    u = abs(x - 0.28 * np.sin(6 * t) * (1 - t))
    width = 0.39 * np.sin(np.pi * t**2.65) ** 0.55
    edge = u - width
    fins = abs(t - (0.65 - 0.53 * u)) - 0.17 * np.maximum(
        0, np.sin(np.pi * (u - 0.18) / 0.7)
    )
    tail = abs(u - (1.15 * (0.32 - t)) ** 2 * 5) - 0.23 * np.maximum(0, np.sin(t * 11))
    scales = ink(np.sin(51 * t - 1.9 * np.cos(28 * u)), 0.28) * (t < 0.76)
    body = (edge < 0) * (0.52 + 0.18 * scales + 0.25 * np.cos(t * 21 + u * 3))
    body += stroke(edge, 0.034) + ink(t - 0.75 + u * u * 0.65, 0.012) * (edge < 0)
    body *= 1 - 0.99 * np.exp(-(((u - 0.24) / 0.068) ** 4) - ((t - 0.863) / 0.035) ** 4)
    barbel = ink(u - 0.14 - 15 * (t - 0.974) ** 2, 0.018) * (t > 0.8)
    wing = ink(fins, 0.015) + (fins < 0) * (0.4 + 0.23 * np.cos(66 * t + u * 24))
    fan = (ink(tail, 0.021) + 0.44 * (tail < 0)) * (t < 0.32)
    return (body + wing * (u > 0.19) * (u < 0.88) + fan + barbel) * np.minimum(
        1, 15 * t
    )


def sigil():
    tick = ink(np.sin(48 * a), 0.16) * (r > 0.80) * (r < 0.86)
    stud = ink(np.sin(12 * a), 0.3) * ink(r - 0.84, 0.04)
    lace = ink(r - 0.73 - 0.052 * np.cos(12 * a), 0.005)
    return (
        stroke(r - 0.886)
        + ink(r - 0.92, 0.004)
        + tick * 0.61
        + stud
        + lace * 0.54
        + ink(r - 0.66, 0.006)
    )


def movement_forms():
    # Radial caustics, split tips and curved streamers are evaluated in sprite space.
    pi = np.pi
    spokes = abs(np.sin(a * 3))
    twig = np.minimum(abs(spokes - 0.15 * (1 + np.cos(31 * r))), spokes)
    ice = abs(x) - 0.52 * np.minimum(t * 3, (1 - t) * 1.45)
    wind = x + 0.20 * np.sin(8 * t) + 0.06 * np.sin(t * 17)
    tongue = abs(wind) - 0.63 * np.sin(pi * t**0.61) ** 1.35
    bolt = (
        x
        - 0.26 * np.sin(8 * t)
        - 0.08 * np.sin(39 * t)
        - 0.033 * np.sin(81 * t)
        - 0.02 * np.sin(193 * t)
    )
    grain = (
        np.sin(19 * x + 5 * y) + np.sin(15 * y - 7 * x) + 0.45 * np.sin(35 * y + 29 * x)
    )
    disc = r + 0.028 * grain
    mist = np.exp(-4.4 * r * r) * (0.58 + 0.21 * np.sin(grain + 4 * r) + 0.12 * grain)
    hexedge = np.maximum(abs(x), 0.5 * abs(x) + 0.8660254 * abs(y))
    return {
        "comet": (
            np.exp(-x * x / (0.001 + 0.15 * t**3)) * 0.9
            + ink(x, 0.032)
            + 0.25 * ink(abs(x) - 0.32 * t, 0.02)
        )
        * np.sin(pi * t**3) ** 0.7,
        "flare": np.exp(-17 * r * r)
        + (
            0.75 * ink(y, 0.012)
            + 0.35 * ink(x, 0.019)
            + 0.5 * ink(np.sin(a * 4), 0.019)
        )
        * np.exp(-2 * r * r),
        "bolt": (
            stroke(bolt, 0.022)
            + 0.5 * ink(bolt + 0.13, 0.006)
            + 0.65 * ink(bolt + 1.65 * (t - 0.38), 0.013) * (t < 0.38)
        )
        * np.sin(pi * t) ** 0.38,
        "blade": (
            stroke(r - 0.83, 0.023)
            + 0.55 * ink(r - 0.7, 0.012)
            + 0.75 * ((r > 0.82 - 0.18 * np.maximum(0, np.cos(a)) ** 3) & (r < 0.83))
        )
        * np.maximum(0, np.cos(a)) ** 0.75,
        "mist": mist,
        "flame": (
            stroke(tongue, 0.053)
            + 0.74 * (tongue < 0)
            + 0.54 * ink(tongue + 0.24, 0.04)
        )
        * np.sin(pi * t) ** 0.56,
        "ice": (
            stroke(ice, 0.024)
            + (ice < 0) * (0.20 + 0.4 * (x < 0) + 0.3 * np.cos(11 * t + x) ** 2)
            + 0.5 * ink(x + 0.11 * np.sin(pi * t), 0.011) * (ice < 0)
        )
        * np.sin(pi * t) ** 0.18,
        "flake": (
            ink(twig * r, 0.021)
            + 0.6
            * ink((spokes - 0.43) * r + abs(r - 0.53) * 1.9, 0.026)
            * (spokes < 0.43)
        )
        * (r < 0.89)
        + stroke(r - 0.18, 0.019),
        "drop": np.exp(-x * x * 7) * np.sin(t * pi) ** 1.2,
        "wave": stroke(r - 0.85, 0.017)
        + 0.38 * ink(r - 0.72, 0.009)
        + 0.26 * np.exp(-(((r - 0.79) / 0.10) ** 2)),
        "bubble": stroke(r - 0.79, 0.018)
        + 0.45 * np.exp(-(((r - 0.71) / 0.11) ** 2))
        + np.exp(-45 * ((x + 0.32) ** 2 + (y + 0.52) ** 2))
        + 0.10 * (r < 0.77),
        "crack": (
            stroke(bolt, 0.031)
            + 0.78 * ink(bolt - 0.9 * (t - 0.44), 0.014) * (t > 0.44)
            + 0.4 * ink(bolt - 0.08, 0.009)
        )
        * np.sin(t * pi) ** 0.5,
        "coil": (
            stroke(np.sin(2 * a + 8 * r), 0.11)
            + 0.53 * ink(np.sin(2 * a + 11 * r), 0.07)
            + 0.17
        )
        * np.sin(pi * np.minimum(1, r)) ** 0.6,
        "lens": stroke(hexedge - 0.80, 0.014)
        + 0.55 * ink(hexedge - 0.73, 0.008)
        + (hexedge < 0.78)
        * (0.07 + 0.29 * r * r + 0.15 * ink(np.sin(x * 13 + 9 * y), 0.16)),
        "halo": stroke(r - 0.82, 0.023)
        + 0.35 * ink(r - 0.77, 0.009)
        + 0.64 * ink(disc - 0.87, 0.009)
        + 0.12 * (r < 0.8)
        + 0.69 * ink(np.sin(a * 8), 0.19) * ink(r - 0.69, 0.075),
        "beam": (
            np.exp(-x * x * 3.8) * 0.56
            + ink(x, 0.055)
            + 0.57 * ink(abs(x) - 0.43, 0.025)
            + 0.38 * ink(abs(x) - 0.64, 0.014)
        )
        * np.sin(t * pi) ** 0.35,
    }


def forms():
    h = np.maximum(abs(x), 0.5 * abs(x) + 0.8660254 * abs(y))
    return {
        **movement_forms(),
        "petal": petal(),
        "koi": koi(),
        "cell": stroke(h - 0.78, 0.029)
        + 0.43 * ink(h - 0.66, 0.015)
        + (h < 0.77) * (0.08 + 0.21 * y**2)
        + 0.5 * ink(h - 0.09, 0.03),
        "ring": sigil(),
        "wake": stroke(r - 0.78, 0.018) * ((a + np.pi) / (2 * np.pi)) ** 2,
        "star": (
            np.exp(-r * r * 8) + stroke(np.sqrt(abs(x)) + np.sqrt(abs(y)) - 0.69, 0.09)
        )
        * np.maximum(0, 1 - r),
        "glow": np.exp(-r * r * 4.8) * (r < 1),
        "streak": ink(x, 0.12) * np.exp(-3.7 * (y + 0.18) ** 2),
        "shard": stroke(abs(x) + abs(y) * 0.5 - 0.47, 0.03)
        + (abs(x) + abs(y) * 0.5 < 0.46) * (0.19 + 0.54 * (x > 0)),
    }


if __name__ == "__main__":
    images = {}
    for name, alpha in forms().items():
        alpha = np.clip(
            alpha * np.clip((1 - np.maximum(abs(x), abs(y))) * 19, 0, 1), 0, 1
        )
        # Quantize coverage, retaining soft edges and a white, tintable core.
        img = Image.fromarray((alpha * 63).round().astype("uint8") * 4)
        out = Image.new("LA", img.size, (255, 0))
        out.putalpha(img)
        buffer = io.BytesIO()
        out.resize((256, 256), Image.Resampling.LANCZOS).save(
            buffer, "PNG", optimize=True
        )
        images[name] = (
            "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        )
    dest = Path(__file__).resolve().parents[1] / "core_daemon/data/vfx_forms.json"
    dest.write_text(json.dumps(images, indent=2) + "\n", encoding="utf8")
