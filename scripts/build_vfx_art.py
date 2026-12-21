"""Regenerate seamless linear material channels for the 3-D VFX meshes.

Run .venv/Scripts/python scripts/build_vfx_art.py at the repository root.
UV wraps in both directions. These RGB textures contain scalar fields with
no baked lighting, color, opacity or timing.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

DEST = Path(__file__).resolve().parents[1] / "public/vfx/art"
SIDE = 512
axis = (np.arange(SIDE) + 0.5) / SIDE
x, y = np.meshgrid(axis, axis)


def write(name, *fields):
    data = np.stack(fields, axis=-1)
    data = np.rint(np.clip(data, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(data).save(DEST / f"{name}.png", optimize=True)


def field(seed, u=x, v=y, w=5, h=5, octaves=5, decay=0.54):
    """Interpolated periodic scalar field, with independent axial frequencies."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(u)
    for i in range(octaves):
        samples = rng.standard_normal((h, w))
        out += decay**i * map_coordinates(samples, (h * v, w * u), mode="grid-wrap")
        w *= 2
        h *= 2
    return out


def flow():
    # Carry the streamlines through four shear fields, following the distorted
    # coordinates at the previous stage. Coarse and fine ridges stay coherent.
    u, v = x.copy(), y.copy()
    for i in range(4):
        gain = 0.052 * 0.56**i
        u += gain * field(8 + i, u, v, 3, 4, 3)
        v += 0.45 * gain * field(24 + i, u, v, 2, 5, 3)
    contour = field(100, u, v, 4, 11, 4)
    broad = field(120, u, v, 3, 6, 5, 0.61)
    vein = np.exp(-np.square(contour / 0.15))
    vein += 0.48 * np.exp(-np.square((contour - 0.5) / 0.08))
    vein += 0.3 * gaussian_filter(vein, 3, mode="wrap")
    # R = advected mist, G = bright threads, B = undistorted displacement.
    write("current", 0.5 + 0.21 * broad, vein, 0.5 + 0.2 * field(7))


def fracture(seed, density, u, v):
    """Distance to a split between irregular polygons on a torus."""
    points = np.random.default_rng(seed).random((density, 2))
    tree = cKDTree(points, boxsize=1.0)
    distances, indices = tree.query(np.stack([u % 1, v % 1], axis=-1), k=2)
    delta = np.diff(points[indices], axis=-2).squeeze(axis=-2)
    spacing = np.linalg.norm(delta - np.rint(delta), axis=-1)
    a, b = distances.transpose(2, 0, 1)
    distance = (b**2 - a**2) / (2 * spacing)
    return np.exp(-np.square(distance / 0.0018)), points[indices[..., 0], 0]


def ice():
    # Cleavage planes, sparse secondary fissures, vertical frost and inclusions.
    u = x + 0.009 * field(27, w=9, h=8, decay=0.7)
    v = y + 0.006 * field(28, w=8, h=9, decay=0.7)
    cracks, facets = fracture(170, 19, u, v)
    fine, _ = fracture(258, 83, u, v)
    cracks *= np.clip(0.36 + 0.52 * field(29), 0.06, 1)
    fine *= np.clip(0.08 + 0.34 * field(30), 0, 0.65)
    needles = np.maximum(0, field(31, u, v, 47, 4, 4) - 0.83)
    inclusions = np.maximum(0, field(32, w=143, h=137, octaves=2) - 1.93)
    # R = internal planes, G = cracks, B = striations and trapped air.
    write(
        "cleavage",
        0.16 + 0.6 * facets + 0.14 * field(33, u, v, 6, 5),
        cracks + fine + 0.38 * gaussian_filter(cracks, 2.1, mode="wrap"),
        0.31 * needles + 0.89 * inclusions,
    )


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    flow()
    ice()
