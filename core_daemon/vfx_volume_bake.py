"""Reading, checking and writing gas recordings (public/vfx/volume layout).

A recording is one PNG that src/vfx/gas.ts and the engine runtimes read: each row one Y slice holding Z sections of X,
frames stacked from top to bottom. Red and green are two measured amounts of the gas, blue the key light that reaches the voxel.
"""

import io

import numpy as np
from PIL import Image


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


WALL_LIMIT = dict(side=0.06, top=0.10)


def wall_contact(volume):
    """{side, top, sideMax, topMax, pass} for a stored volume [frames, y, z, x, 3] (uint8 or 0..1)."""
    v = np.asarray(volume)
    scale = 255.0 if v.dtype == np.uint8 else 1.0
    n, ny, nz, nx, _ = v.shape
    k = nx / 64
    s, t = int(np.ceil(7 * k)), int(np.ceil(14 * k))
    side_w, top_w = 0.5 * 7 * k, 0.5 * 14 * k
    out = dict(side=0.0, top=0.0, sideMax=0.0, topMax=0.0)
    for c in (0, 1):
        g = v[..., c].astype("f4") / scale
        mass = g.sum(axis=(1, 2, 3))
        if mass.max() <= 0:
            continue
        live = mass >= 0.1 * mass.max()
        walls = (g[:, :, :, s].sum((1, 2)) + g[:, :, :, nx - 1 - s].sum((1, 2))
                 + g[:, :, s, :].sum((1, 2)) + g[:, :, nz - 1 - s, :].sum((1, 2)))
        side = (walls * side_w / np.maximum(mass, 1e-9))[live]
        top = (g[:, ny - 1 - t].sum((1, 2)) * top_w / np.maximum(mass, 1e-9))[live]
        out["side"], out["sideMax"] = max(out["side"], float(side.mean())), max(out["sideMax"], float(side.max()))
        out["top"], out["topMax"] = max(out["top"], float(top.mean())), max(out["topMax"], float(top.max()))
    out = {key: round(val, 4) for key, val in out.items()}
    out["pass"] = out["side"] <= WALL_LIMIT["side"] and out["top"] <= WALL_LIMIT["top"]
    return out


def read_volume(path, entry):
    """A stored volume PNG (a path, or the PNG bytes) as uint8 [frames, y, z, x, 3]."""
    x, y, z = entry["size"]
    source = io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else path
    return np.asarray(Image.open(source).convert("RGB")).reshape(entry["frames"], y, z, x, 3)


def thumbnail(entry, png, height=128):
    """A small preview PNG of a stored volume: the middle frame seen from the side, each pixel the strongest
    voxel along the view (max projection), fire orange and smoke grey on a dark ground."""
    v = read_volume(png, entry)[entry["frames"] // 2].astype("f4") / 255
    heat, soot = v[..., 0].max(axis=1), v[..., 1].max(axis=1)  # [y, x]
    rgb = (np.array([24, 26, 30], "f4") / 255
           + np.minimum(soot, 1)[..., None] * np.array([0.78, 0.8, 0.84], "f4")
           + np.minimum(heat * 1.4, 1)[..., None] * np.array([1.0, 0.56, 0.16], "f4"))
    # Rows run from the bottom of the box up; the picture has the top first.
    image = Image.fromarray((np.clip(rgb, 0, 1)[::-1] * 255 + 0.5).astype("u1"), "RGB")
    width = max(1, round(image.width * height / image.height))
    out = io.BytesIO()
    image.resize((width, height), Image.LANCZOS).save(out, "PNG", optimize=True)
    return out.getvalue()


def encode(heat, soot):
    """Same as scripts/build_vfx_volume.py encode(), with optical depth per cell scaled by 64 / width."""
    step = 0.24 * 64 / soot.shape[2]
    depth = np.zeros_like(soot)
    for y in reversed(range(soot.shape[1] - 1)):
        previous = depth[:, y + 1] + step * soot[:, y + 1]
        depth[:-1, y, 1:] = 0.5 * (previous[:-1, 1:] + previous[1:, :-1])
    transmission = np.exp(-depth) * smooth(0, 0.046, soot)
    rgb = np.stack([heat, soot, transmission], axis=-1)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype("uint8").transpose(1, 0, 2, 3)
