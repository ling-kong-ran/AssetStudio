"""Bake two original 3-D gas simulations with NumPy, SciPy and Pillow.

Run python scripts/build_vfx_volume.py [rise|blast]. Each PNG row contains
64 consecutive 64-wide Z sections, X fastest, Y increasing from the top
row. Frames stack vertically. RGB = temperature, soot, key-light transmission.
The PNG is just a lossless, file:// compatible container for the scalar grids.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dstn, idstn
from scipy.ndimage import (
    gaussian_filter,
    map_coordinates,
    maximum_filter,
    minimum_filter,
)

OUT = Path(__file__).resolve().parents[1] / "public/vfx/volume"
FRAMES = 32
SIDE = 64


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def sample(grid, coords):
    return map_coordinates(grid, coords, order=1, mode="constant")


def transport(field, forward, reverse):
    # Semi-Lagrangian MacCormack correction with a monotone limiter. Without
    # correction the narrow sheets are obliterated before reaching the top.
    displaced = sample(field, forward)
    corrected = displaced + 0.5 * (field - sample(displaced, reverse))
    return np.clip(
        corrected,
        sample(minimum_filter(field, 3), forward),
        sample(maximum_filter(field, 3), forward),
    )


def pressure_kernel(shape):
    # Laplacian spectrum for zero exterior pressure on the six open faces.
    k = [2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1)) - 2 for n in shape]
    return (1 / sum(np.ix_(*k))).astype("f")


def project(velocity, expansion, kernel):
    # Matched backward divergence and forward gradient on the interior grid.
    divergence = sum(v - np.roll(v, 1, i) for i, v in enumerate(velocity))
    spectral = dstn(divergence - expansion, type=1, workers=4)
    p = idstn(spectral * kernel, type=1, workers=4)
    for i, v in enumerate(velocity):
        v -= np.roll(p, -1, i) - p


def confine(velocity, strength):
    # Recover the sub-grid eddy energy lost to interpolation with N x curl(u).
    curl = np.array(
        [
            np.gradient(velocity[k], axis=j) - np.gradient(velocity[j], axis=k)
            for j, k in ((1, 2), (2, 0), (0, 1))
        ]
    )
    normal = np.array(np.gradient(np.linalg.norm(curl, axis=0)))
    normal /= 1e-4 + np.linalg.norm(normal, axis=0)
    velocity += strength * np.cross(normal, curl, axis=0)


def noise(rng, shape, scale):
    n = gaussian_filter(rng.standard_normal(shape, dtype="f"), scale)
    return n / n.std()


def campfire(grid, rng):
    """Several pulsing fuel inlets entrain colder surrounding air."""
    # Only the bottom cells contain fuel. Retain a compact source mask.
    z, y, x = grid[:, :, :11]
    x, z = x - 31.5, z - 31.5
    lift = 0.8 * noise(rng, x.shape, 1.8)
    jets = []
    for i in range(15):
        theta = 2.4 * i
        radius = 14 * (i / 15) ** 0.63
        u = x - radius * np.cos(theta)
        v = z - radius * np.sin(theta)
        width = rng.uniform(2.65, 4.8)
        falloff = (u * u + v * v) / width**2
        falloff += ((y - 3.3 - lift) / 3.4) ** 2
        jets.append(np.exp(-falloff) * rng.uniform(1.0, 1.5))
    tilt = [noise(rng, x.shape, 3.0) for _ in range(3)]

    def feed(step, velocity, heat, soot):
        phase = step * np.pi / FRAMES
        pulses = [
            jet * (0.7 + 0.29 * np.cos(phase * (i % 5 + 2) + i * 2.72))
            for i, jet in enumerate(jets)
        ]
        fuel = np.maximum.reduce(pulses)
        inlet = np.s_[:, :11]
        heat[inlet] = np.maximum(heat[inlet], fuel)
        soot[inlet] = np.maximum(soot[inlet], fuel)
        wind = 0.11 * np.cos(phase * 2)
        for i, u in enumerate(velocity):
            target = tilt[i] * 0.29
            if i == 1:
                target = target + 1.4 + 0.8 * fuel
            u[inlet] += (target - u[inlet]) * fuel * 0.53
        velocity[2] += (0.013 + 0.032 * wind) * soot
        return 0

    return feed


def detonation(grid, rng):
    """Ignite a turbulent charge with several asymmetrical radial gas jets."""
    center = np.array([31.5, 11, 31.5], dtype="f")
    delta = grid - center[:, None, None, None]
    r = np.linalg.norm(delta, axis=0)
    fine = noise(rng, r.shape, 0.96)
    coarse = noise(rng, r.shape, 2.1)
    source = np.exp(-((r / 6.4) ** 2))
    fuel = smooth(9.3, 6.2, r + 1.65 * coarse + 0.96 * fine)
    ignition = smooth(7, 4, r)
    dust = smooth(15, 8, r + 1.37 * coarse) * smooth(8, 1, grid[1])
    jets = np.zeros_like(grid)
    for i in range(13):
        theta = i * 2.4
        direction = np.array(
            [np.sin(theta), 0.11 + (i % 4) ** 2 * 0.24, np.cos(theta)], "f"
        )
        d = direction[:, None, None, None] / np.linalg.norm(direction)
        distance = np.sum((delta - d * rng.uniform(6.8, 10.8)) ** 2, axis=0)
        lobe = np.exp(-distance / rng.uniform(9, 19))
        jets += d * lobe * rng.uniform(2.8, 4.1)
        source += lobe * 0.74
        fuel = np.maximum(fuel, smooth(0.09, 0.64, lobe))
        ignition = np.maximum(
            ignition, smooth(0.08, 0.54, lobe) * rng.uniform(0.34, 1.1)
        )
    for u in jets:
        u += 0.64 * noise(rng, r.shape, 1.1) * source

    def feed(step, velocity, heat, soot):
        if step == 0:
            heat[:] = fuel * np.clip(
                0.38 + ignition * 0.91 + fine * 0.19 - coarse * 0.12, 0.07, 1.37
            )
            soot[:] = fuel * np.clip(
                1.17 - ignition * 0.36 - fine * 0.16 + 0.12 * coarse, 0.33, 1.22
            )
            velocity[:] = jets
        if step < 16:
            soot[:] = np.maximum(soot, dust * 0.67)
            velocity[1] += dust * 0.12
        if step < 10:
            # Target divergence supplies the rapid initial expansion.
            return 0.69 * np.exp(-0.19 * step) * source
        return 0

    return feed


def solve(burst, motion=False):
    """Yield (heat, soot) per frame, plus the frame's displacement in cells
    when motion is set: the post-projection velocity of both solver steps
    that carry the frame to the next one, as (z, y, x) components."""
    shape = (SIDE, SIDE if burst else 96, SIDE)
    grid = np.indices(shape, dtype="f")
    rng = np.random.default_rng(4029)
    velocity = np.zeros_like(grid)
    heat, soot = np.zeros((2, *shape), dtype="f")
    kernel = pressure_kernel(shape)
    inject = (detonation if burst else campfire)(grid, rng)
    warmup = 0 if burst else 88
    overlap = 0 if burst else 9
    frames, moves = [], []
    for step in range(warmup + (FRAMES + overlap) * 2):
        expansion = inject(step, velocity, heat, soot)
        if step >= warmup and step % 2 == 0:
            frames.append(np.stack((heat, soot)))
        velocity *= 0.943 if burst else 0.958
        velocity[1] += (0.078 if burst else 0.134) * heat
        velocity[1] += (0.012 if burst else 0.03) * soot
        if not burst:
            # Stretch the hottest jets vertically before they break into eddies.
            velocity[::2] *= 1 - 0.32 * smooth(0.1, 0.65, heat)
        confine(velocity, 0.27 if burst else 0.145)
        velocity[:, :, 0] = velocity[:, :, -1] = 0
        velocity[:, 0] = velocity[:, -1] = 0
        velocity[:, :, :, 0] = velocity[:, :, :, -1] = 0
        project(velocity, expansion, kernel)
        if motion and step >= warmup:
            if step % 2 == 0:
                moves.append(velocity.copy())
            else:
                moves[-1] += velocity
        departure, arrival = grid - velocity, grid + velocity
        for u in velocity:
            u[:] = sample(u, departure)
        heat = transport(heat, departure, arrival)
        soot = transport(soot, departure, arrival)
        heat = np.maximum(heat * (0.982 if burst else 0.99) - 0.0098, 0)
        soot *= 0.994
    # Overlap two pieces of the continuous simulation with a C1 taper. The
    # seam itself is a normal advected frame interval, including for the soot.
    for i in range(overlap):
        w = smooth(0, overlap, i)
        frames[i] = frames[i] * w + frames[i + FRAMES] * (1 - w)
        if motion:
            moves[i] = moves[i] * w + moves[i + FRAMES] * (1 - w)
    z, y, x = grid
    edge = np.minimum.reduce([x, z, 63 - x, 63 - z])
    fade = smooth(0, 7, edge) * smooth(shape[1] - 1, shape[1] - 15, y)
    fade *= smooth(0, 2, y)
    for i, (heat, soot) in enumerate(frames[:FRAMES]):
        if motion:
            yield heat * fade, soot * fade, moves[i]
        else:
            yield heat * fade, soot * fade


def encode(heat, soot):
    # Integrate optical depth along a sloping key (-X,+Y,+Z) using the
    # previous row. No view direction is baked into the fields.
    depth = np.zeros_like(soot)
    for y in reversed(range(soot.shape[1] - 1)):
        previous = depth[:, y + 1] + 0.24 * soot[:, y + 1]
        depth[:-1, y, 1:] = 0.5 * (previous[:-1, 1:] + previous[1:, :-1])
    transmission = np.exp(-depth) * smooth(0, 0.046, soot)
    rgb = np.stack([heat, soot, transmission], axis=-1)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype("uint8").transpose(1, 0, 2, 3)


def bake(name):
    frames = [encode(*pair) for pair in solve(name == "blast")]
    atlas = np.stack(frames).reshape(-1, SIDE * SIDE, 3)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".png")
    Image.fromarray(atlas).save(path, compress_level=9)
    print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("rise", "blast"):
        if name not in ("rise", "blast"):
            raise SystemExit("Expected rise or blast")
        bake(name)
