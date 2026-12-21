"""Lit flipbooks: six-way lightmaps, emission and motion vectors baked from gas frames.

Grids are indexed (z, y, x) as in scripts/build_vfx_volume.py, y up. The
orthographic camera sits on the +z side looking down -z, so camera space is
x right, y up, z toward the viewer, and each cell spans `scale` pixels.
Every direction passed around here points TOWARD the light, in camera space.

Texture A: RGB = light from right (+x), top (+y), back (-z); A = opacity.
Texture B: RGB = light from left (-x), bottom (-y), front (+z); A = emissive.
Texture M: RG = motion to the next frame in cell UV (u right, v up), stored
as mv / (2 * mvScale) + 0.5; B = depth of the visible centre, 0 at the near
face of the bounds; A = 1. All three are linear 8-bit, frames row-major from
the top-left of the atlas. `shade` is the reference for the engine shaders.
"""

from math import ceil, log2, sqrt

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

VERSION = 1
# Extinction per cell for unit soot. The three.js march uses 36 per box width
# of 64 cells, so the flipbook matches the volume preview's thickness.
SIGMA = 36 / 64
# Second scattering octave at half extinction (Wrenninge et al. 2013). It
# lifts the self-shadowed core the way multiple scattering does.
LIFT = 0.5
TOWARD = np.array(
    [(1, 0, 0), (0, 1, 0), (0, 0, -1), (-1, 0, 0), (0, -1, 0), (0, 0, 1)], "f8"
)
CHANNELS = {
    "a": ["right", "top", "back", "opacity"],
    "b": ["left", "bottom", "front", "emissive"],
    "m": ["motionU", "motionV", "depth", "one"],
}
# Below half an 8-bit step the texel is empty and only carries padding.
VISIBLE = 0.5 / 255


def optical_depth(density, toward, step=0.5):
    """Optical depth from every cell centre to the light, nothing outside the grid."""
    d = np.asarray(toward, "f8")[::-1]
    d = d / np.linalg.norm(d)
    axis = int(np.abs(d).argmax())
    if abs(d[axis]) > 1 - 1e-9:
        # Unit-step trapezoid along the axis; the general march agrees.
        if d[axis] > 0:
            total = np.flip(np.cumsum(np.flip(density, axis), axis), axis)
        else:
            total = np.cumsum(density, axis)
        return total - 0.5 * density
    shape = np.array(density.shape)
    start = np.indices(density.shape, "f4").reshape(3, -1)
    tau = 0.5 * density.astype("f8").ravel()
    alive = np.arange(start.shape[1])
    k = 1
    while alive.size:
        p = start[:, alive] + (k * step * d)[:, None].astype("f4")
        inside = np.all((p > -1) & (p < shape[:, None]), axis=0)
        alive, p = alive[inside], p[:, inside]
        tau[alive] += map_coordinates(density, p, order=1, mode="grid-constant")
        k += 1
    return (tau * step).reshape(density.shape).astype("f4")


def transmittance(density, toward, lift=LIFT):
    tau = optical_depth(density, toward)
    return (np.exp(-tau) + lift * np.exp(-0.5 * tau)) / (1 + lift)


def render(soot, heat=None, velocity=None, lights=TOWARD, scale=2, sigma=SIGMA, lift=LIFT):
    """Integrate one frame along the view rays; arrays come back in image
    orientation (row 0 at the top). light holds the average single-scattered
    light of the visible smoke per direction, not premultiplied."""
    density = sigma * np.asarray(soot, "f4")
    nz, ny, nx = density.shape

    def up(field):
        field = np.asarray(field, "f4")
        for axis, n in enumerate(field.shape):
            if scale > 1:
                x = (np.arange(n * scale) + 0.5) / scale - 0.5
                lo = np.floor(x).astype(int)
                f = (x - lo).astype("f4").reshape([-1] + [1] * (2 - axis))
                lo, hi = np.clip(lo, 0, n - 1), np.clip(lo + 1, 0, n - 1)
                field = field.take(lo, axis) * (1 - f) + field.take(hi, axis) * f
        return field

    rho = np.maximum(up(density), 0)
    h = 1 / scale
    absorb = -np.expm1(-rho * h)
    # Camera on the high z side: the ray meets the last slices first.
    tau = np.flip(np.cumsum(np.flip(rho * h, 0), 0), 0)
    before = np.exp(rho * h - tau)
    weight = before * absorb
    alpha = weight.sum(0)
    safe = np.maximum(alpha, 1e-8)

    def seen(field):
        return (weight * up(field)).sum(0) / safe

    out = {
        "alpha": alpha,
        "light": np.array([seen(transmittance(density, l, lift)) for l in lights]),
    }
    if heat is None:
        out["emission"] = np.zeros_like(alpha)
    else:
        # Emitter and absorber share each slab: integral of T over the slab.
        span = np.where(rho > 1e-6, absorb / np.maximum(rho, 1e-6), h)
        out["emission"] = (sigma * up(heat) * before * span).sum(0)
    if velocity is None:
        out["motion"] = np.zeros((2, *alpha.shape), "f4")
    else:
        out["motion"] = np.array([seen(velocity[2]) / nx, seen(velocity[1]) / ny])
    slices = np.arange(nz * scale, dtype="f4")
    near = (nz * scale - slices - 0.5) / (nz * scale)
    out["depth"] = (weight * near[:, None, None]).sum(0) / safe
    out["depth"][alpha < 1e-8] = 1
    return {k: np.flip(v, -2).astype("f4") for k, v in out.items()}


def layout(count):
    columns = 2 ** ceil(log2(sqrt(count))) if count > 1 else 1
    return columns, ceil(count / columns)


def _byte(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype("uint8")


def _pad(fields, visible):
    # Copy the nearest visible texel into empty ones so bilinear filtering
    # and motion-shifted samples never pull in black edges.
    if visible.all() or not visible.any():
        return fields
    rows, cols = distance_transform_edt(
        ~visible, return_distances=False, return_indices=True
    )
    return fields[..., rows, cols]


def _round_up(x, digits=3):
    x = float(x)
    if x <= 0:
        return 1.0
    e = 10.0 ** (np.floor(np.log10(x)) - digits + 1)
    return float(np.ceil(x / e) * e)


def verify(frames, loop, emissive_scale=1.0, steps=5):
    """Scale each motion vector by the share of it that the next frame
    confirms. Gas streams through a fixed inlet or a fixed fade while the
    pattern there stands still; shifting it by the gas velocity doubles
    the edge. Returns new motion fields; the last one-shot frame is kept."""
    ch, cw = frames[0]["alpha"].shape
    rows, cols = np.mgrid[:ch, :cw].astype("f4")

    def seen(f):
        return np.stack([f["alpha"], f["emission"] / emissive_scale])

    out = []
    for i, f in enumerate(frames):
        if i + 1 == len(frames) and not loop:
            out.append(f["motion"])
            break
        here, there = seen(f), seen(frames[(i + 1) % len(frames)])
        ks = np.linspace(1, 0, steps)
        residual = []
        for k in ks:
            at = [rows - k * f["motion"][1] * ch, cols + k * f["motion"][0] * cw]
            moved = np.stack([map_coordinates(c, at, order=1, mode="nearest") for c in there])
            # Small tilt toward k = 1 so flat regions keep the simulated motion.
            residual.append(gaussian_filter(np.abs(here - moved).sum(0), 2) + 1e-3 * (1 - k))
        share = gaussian_filter(ks[np.argmin(residual, 0)].astype("f4"), 1.5)
        out.append(f["motion"] * share)
    return out


def pack(frames, fps=30, loop=False, bounds=None, confirm=True):
    """Encode rendered frames (from `render`) into atlases A, B, M and the sidecar."""
    n = len(frames)
    ch, cw = frames[0]["alpha"].shape
    columns, rows = layout(n)
    visible = [f["alpha"] > VISIBLE for f in frames]
    emission = np.concatenate([f["emission"][f["emission"] > 1e-6] for f in frames])
    emissive_scale = _round_up(np.percentile(emission, 99.9)) if emission.size else 1.0
    if confirm and n > 1:
        motions = verify(frames, loop, emissive_scale)
        frames = [{**f, "motion": m} for f, m in zip(frames, motions)]
    speed = [np.abs(f["motion"][:, v]).max() for f, v in zip(frames, visible) if v.any()]
    mv_scale = _round_up(max(speed, default=0), 2)
    if mv_scale < 1e-3:
        mv_scale = 1e-3
    atlas = np.zeros((3, rows * ch, columns * cw, 4), "uint8")
    for i, (f, v) in enumerate(zip(frames, visible)):
        light = _pad(f["light"], v)
        motion = _pad(f["motion"], v)
        depth = _pad(f["depth"], v)
        y, x = (i // columns) * ch, (i % columns) * cw
        cell = np.s_[y : y + ch, x : x + cw]
        atlas[0][cell] = _byte(np.stack([*light[:3], f["alpha"]], -1))
        atlas[1][cell] = _byte(
            np.stack([*light[3:], f["emission"] / emissive_scale], -1)
        )
        atlas[2][cell] = _byte(
            np.stack([*(motion / (2 * mv_scale) + 0.5), depth, np.ones_like(depth)], -1)
        )
    meta = {
        "format": "assetstudio.lit-flipbook",
        "version": VERSION,
        "columns": columns,
        "rows": rows,
        "frames": n,
        "fps": fps,
        "loop": bool(loop),
        "cell": [cw, ch],
        "mvScale": mv_scale,
        "emissiveScale": emissive_scale,
        "colorSpace": "linear",
        "channels": CHANNELS,
        "order": "row-major from the top-left cell",
        "uv": "per cell, origin bottom-left, u right, v up",
        "camera": {
            "projection": "orthographic",
            "right": [1, 0, 0],
            "up": [0, 1, 0],
            "toward": [0, 0, 1],
            "bounds": bounds,
        },
        "lighting": {
            "extinctionPerCell": SIGMA,
            "lift": LIFT,
            "directions": "toward the light, camera space; back = -z, front = +z",
        },
        "motionConfirmed": bool(confirm and n > 1),
    }
    return atlas[0], atlas[1], atlas[2], meta


def sample(atlas, meta, frame, uv):
    """Bilinear sample of one cell, clamped half a texel inside its edges."""
    cw, ch = meta["cell"]
    y0 = (frame // meta["columns"]) * ch
    x0 = (frame % meta["columns"]) * cw
    col = x0 + np.clip(uv[0] * cw - 0.5, 0, cw - 1)
    row = y0 + np.clip((1 - uv[1]) * ch - 0.5, 0, ch - 1)
    return np.stack(
        [
            map_coordinates(atlas[..., c], [row, col], order=1, mode="nearest")
            for c in range(atlas.shape[-1])
        ],
        -1,
    )


def cell_uv(meta):
    cw, ch = meta["cell"]
    u = (np.arange(cw) + 0.5) / cw
    v = 1 - (np.arange(ch) + 0.5) / ch
    return np.stack(np.meshgrid(u, v))


def six_way(a_rgb, b_rgb, toward):
    """Light of a unit white directional light from `toward` (camera space)."""
    d = np.asarray(toward, "f8")
    d = d / np.linalg.norm(d)
    # A holds +x, +y and -z (back); B holds -x, -y and +z (front).
    side = [a_rgb[..., 0] if d[0] > 0 else b_rgb[..., 0],
            a_rgb[..., 1] if d[1] > 0 else b_rgb[..., 1],
            a_rgb[..., 2] if d[2] < 0 else b_rgb[..., 2]]
    return sum(m * c * c for m, c in zip(side, d))


def blackbody(e, cold=900.0, hot=3200.0):
    """Ramp from emission to colour: intensity e, hue of a black body at a
    temperature between cold and hot kelvin, brightest channel equal to e."""
    lam = np.array([0.61, 0.55, 0.465])
    temp = cold + (hot - cold) * np.clip(e, 0, 1)[..., None]
    rgb = 1 / (lam**5 * np.expm1(14388 / (lam * temp)))
    return np.asarray(e)[..., None] * rgb / rgb.max(-1, keepdims=True)


def shade(a, b, m, meta, time, toward, color=(1, 1, 1), ambient=(0, 0, 0),
          albedo=(1, 1, 1), emissive=1.0, ramp=(900.0, 3200.0), motion=True, uv=None):
    """Reference runtime shader. Returns premultiplied RGBA in 0..1 for one
    cell (blend One, OneMinusSrcAlpha). uint8 atlases are read as byte / 255."""
    a, b, m = (np.asarray(t, "f4") / 255 for t in (a, b, m))
    n = meta["frames"]
    f = time * meta["fps"]
    if meta["loop"]:
        f %= n
        i = int(np.floor(f)) % n
        j = (i + 1) % n
    else:
        f = float(np.clip(f, 0, n - 1))
        i = min(int(np.floor(f)), n - 1)
        j = min(i + 1, n - 1)
    t = f - i
    if uv is None:
        uv = cell_uv(meta)
    if motion:
        scale = 2 * meta["mvScale"]
        mv_i = (sample(m, meta, i, uv)[..., :2] - 0.5) * scale
        mv_j = (sample(m, meta, j, uv)[..., :2] - 0.5) * scale
        uv_i = uv - np.moveaxis(mv_i, -1, 0) * t
        uv_j = uv + np.moveaxis(mv_j, -1, 0) * (1 - t)
    else:
        uv_i = uv_j = uv
    ta = (1 - t) * sample(a, meta, i, uv_i) + t * sample(a, meta, j, uv_j)
    tb = (1 - t) * sample(b, meta, i, uv_i) + t * sample(b, meta, j, uv_j)
    direct = six_way(ta[..., :3], tb[..., :3], toward)[..., None] * np.asarray(color)
    fill = (ta[..., :3].sum(-1) + tb[..., :3].sum(-1))[..., None] / 6 * np.asarray(ambient)
    alpha = ta[..., 3:]
    rgb = alpha * np.asarray(albedo) * (direct + fill)
    rgb = rgb + emissive * blackbody(tb[..., 3], *ramp)
    return np.concatenate([rgb, alpha], -1)
