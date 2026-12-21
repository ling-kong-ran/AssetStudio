"""Turn a gas solver field dump into a product volume (public/vfx/volume layout).

The dump is what `node tools/vfx_sim/run.mjs --fields` writes: fields.json plus
float32 [z][y][x] grids per frame. The volume is the PNG that src/vfxVolume.ts
and the engine runtimes read: each row one Y slice holding Z sections of X,
frames stacked top to bottom, RGB = heat, soot, baked key-light transmission.

Mapping, calibrated against rise.png and blast.png (scripts/build_vfx_volume.py):
- heat = g * (glowFlame * flame + glowTemperature * temperature), the solver's
  own emission weights from fields.json (or `glow`). With `hot`, temperature
  below it does not glow (max(T - hot, 0)). Fire layers draw only this channel.
- soot = g * density. Smoke layers draw only this channel.
- Each channel goes through v -> g * (v / peak) ** k. g puts the 90th percentile
  of the occupied voxels (stored above 1/255) over the whole sequence where the
  reference asset has it, k (1 to 3) brings the median there too where the
  solver's field is flatter: continuous volumes match rise, bursts match blast
  (REFERENCE). The shader constants were tuned on those two, so equal
  histograms give the same visual weight. k never goes below 1, so faint tails
  are not lifted.
- Transmission is encode() of the build script with the same key direction; its
  per-cell optical depth scales by 64 / width so a box keeps the same darkness.
Before scaling, the domain is cropped to where the gas ever is (square in X and
Z around the centre, floor kept) and resampled to the target grid. Edge fading
matches the build script, in proportion to the width. Loops keep the solver's
seam; a frame count change resamples cyclically. keep_aspect grows the crop to the
target grid's proportions instead of stretching. preset_settings() reads the solver
preset's `volume` block (src/vfxSim/presets.json) with the tuned options per preset.
"""

import json
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

# 50th and 90th percentile (0..255) of voxels above 1/255 in rise.png and blast.png.
REFERENCE = {
    False: dict(heat=(41.0, 158.0), soot=(54.0, 123.0)),
    True: dict(heat=(54.0, 233.0), soot=(71.0, 186.0)),
}


def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def read_dump(folder, glow=None, hot=0.0):
    """fields.json and per-frame (heat, soot) float32 grids indexed [z][y][x].
    glow overrides the (flame, temperature) emission weights of the dump; hot is
    the temperature below which gas does not glow (subtracted before weighting)."""
    folder = Path(folder)
    meta = json.loads((folder / "fields.json").read_text(encoding="utf8"))
    if meta.get("format") != "assetstudio.gas-fields":
        raise ValueError("不是气体解算的场数据")
    shape = tuple(meta["shape"])
    if glow is not None:
        if not isinstance(glow, (list, tuple)) or len(glow) != 2:
            raise ValueError("glow 必须为 (flame_weight, temperature_weight) 二元组")
        flame_weight, temperature_weight = float(glow[0]), float(glow[1])
    else:
        ew = meta.get("emissionWeights")
        if isinstance(ew, dict) and "flame" in ew and "temperature" in ew:
            flame_weight, temperature_weight = float(ew["flame"]), float(ew["temperature"])
        elif isinstance(ew, (list, tuple)) and len(ew) == 2:
            flame_weight, temperature_weight = float(ew[0]), float(ew[1])
        else:
            raise ValueError("fields.json 缺少结构化 emissionWeights（flame / temperature），且未提供 glow")

    def grid(field, f):
        name = meta["fields"][field]["file"] % f
        return np.fromfile(folder / name, dtype="<f4").reshape(shape)

    heat, soot = [], []
    for f in range(meta["frames"]):
        glow = flame_weight * grid("flame", f) if flame_weight else 0
        heat.append(np.maximum(glow + temperature_weight * np.maximum(grid("temperature", f) - hot, 0), 0).astype("f4"))
        soot.append(np.maximum(grid("density", f), 0))
    return meta, heat, soot


def mass_extent(heat, soot, share):
    """(half width around the centre in X and Z, top) holding `share` of each frame's gas mass,
    the largest over the sequence and both channels."""
    nz, ny, nx = heat[0].shape
    half, top = 0.0, 0
    for g in list(heat) + list(soot):
        total = float(g.sum())
        if total <= 0:
            continue
        for marginal, n in ((g.sum(axis=(0, 1)), nx), (g.sum(axis=(1, 2)), nz)):
            centre = (np.arange(n) + 0.5 - n / 2)
            order = np.argsort(np.abs(centre), kind="stable")
            held = np.cumsum(marginal[order]) / total
            half = max(half, float(np.abs(centre[order][np.searchsorted(held, share)]) + 0.5))
        held = np.cumsum(g.sum(axis=(0, 2))) / total
        top = max(top, int(np.searchsorted(held, share)) + 1)
    return half, min(top, ny)


def crop_box(heat, soot, margin, aspect=None, level=0.02, mass=None):
    """((z, y, x) slices, side padding, top padding) around all gas of the sequence,
    square in X and Z, floor kept. With aspect (height / width of the target grid) the
    box grows upward or sideways to that proportion, so resampling does not stretch the
    gas; where the box leaves the domain the grids are padded with empty air first.
    Gas counts where it ever exceeds `level` times the channel's peak; with `mass` the box
    instead holds that share of every frame's gas mass (faint far wisps fall outside and
    are faded by the box, wall_contact tells whether that shows)."""
    peak_heat = max(float(h.max()) for h in heat) or 1
    peak_soot = max(float(s.max()) for s in soot) or 1
    seen = np.zeros(heat[0].shape, bool)
    for h, s in zip(heat, soot):
        seen |= (h > level * peak_heat) | (s > level * peak_soot)
    nz, ny, nx = seen.shape
    if not seen.any():
        return np.s_[:, :, :], 0, 0
    z, y, x = (np.flatnonzero(seen.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1)))
    half = max(nx / 2 - x[0], x[-1] + 1 - nx / 2, nz / 2 - z[0], z[-1] + 1 - nz / 2) + margin
    top = int(y[-1]) + 1 + margin
    if mass:
        half, top = mass_extent(heat, soot, mass)
        half, top = half + margin, top + margin
    if not aspect:
        half = min(int(np.ceil(half)), nx // 2, nz // 2)
        top = min(ny, top)
        return np.s_[nz // 2 - half : nz // 2 + half, :top, nx // 2 - half : nx // 2 + half], 0, 0
    half = int(np.ceil(max(half, top / (2 * aspect))))
    top = max(top, int(round(2 * half * aspect)))
    side = max(0, half - nx // 2, half - nz // 2)
    cz, cx = nz // 2 + side, nx // 2 + side
    return np.s_[cz - half : cz + half, :top, cx - half : cx + half], side, max(0, top - ny)


def cut(grid, box, side, top):
    """grid[box] after padding `side` cells of empty air on the X and Z faces and `top` on top."""
    if side or top:
        grid = np.pad(grid, ((side, side), (0, top), (side, side)))
    return grid[box]


def resample(grid, shape):
    """Trilinear resample of cell-centred data to another cell count per axis."""
    if grid.shape == tuple(shape):
        return grid
    axes = [(np.arange(n) + 0.5) * src / n - 0.5 for n, src in zip(shape, grid.shape)]
    coords = np.meshgrid(*axes, indexing="ij")
    return map_coordinates(grid, coords, order=1, mode="nearest").astype("f4")


def retime(frames, count, loop):
    """Linear resample in time. Loops wrap, so the seam stays a normal step."""
    n = len(frames)
    if count == n:
        return frames
    out = []
    for i in range(count):
        t = i * n / count if loop else i * (n - 1) / (count - 1)
        lo = int(t)
        hi = (lo + 1) % n if loop else min(lo + 1, n - 1)
        w = t - lo
        out.append(frames[lo] * (1 - w) + frames[hi] * w)
    return out


def edge_fade(shape, parts=False):
    """The build script's fade (7 cells at the sides, 14 at the top, 2 at the floor of a 64-wide grid).
    parts=True returns the (side, top, floor) factors separately."""
    nz, ny, nx = shape
    k = nx / 64
    z, y, x = np.indices(shape, dtype="f4")
    edge = np.minimum.reduce([x, z, nx - 1 - x, nz - 1 - z])
    side, top, floor = smooth(0, 7 * k, edge), smooth(ny - 1, ny - 1 - 14 * k, y), smooth(0, 2 * k, y)
    return (side, top, floor) if parts else side * top * floor


# Wall contact: how much gas the box cuts off. The side and top fades of edge_fade() hide the
# box faces, but gas that is still dense where the fade begins is cut along a straight line, and
# the box outline shows (from above most of all). Measured on the stored volume, so a shipped PNG
# can be checked without its solver dump: per channel and frame, the gas on the first planes the
# fade leaves untouched (ceil(7k) cells in from each side face, ceil(14k) under the top, k =
# width / 64), times the mass the fade would remove if the gas kept that density through it (half
# the fade width), as a share of the frame's gas. Averaged over the frames that hold at least a
# tenth of the sequence's peak mass; the worse of heat and soot counts.
# Shipped volumes (2026-12): side 0.5-4.5%, top 1.3-7.6%; a column that fills its box 12%,
# an explosion whose smoke reaches the top 16%.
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


def domain_contact(heat, soot):
    """The same measure on the solver dump's own open faces (four sides and the top), where the
    solver lets gas leave and the cut is hard. A crop padded with empty air (keep_aspect) moves the
    box faces away from the gas, so wall_contact alone would miss a cut at the solver's walls."""
    nz, ny, nx = heat[0].shape
    k = nx / 64
    out = dict(side=0.0, top=0.0)
    for channel in (heat, soot):
        mass = np.array([float(g.sum()) for g in channel])
        if mass.max() <= 0:
            continue
        live = mass >= 0.1 * mass.max()
        side = np.array([float(g[:, :, 0].sum() + g[:, :, -1].sum() + g[0].sum() + g[-1].sum()) for g in channel])
        top = np.array([float(g[:, -1].sum()) for g in channel])
        side = (side * 0.5 * 7 * k / np.maximum(mass, 1e-9))[live]
        top = (top * 0.5 * 14 * k / np.maximum(mass, 1e-9))[live]
        out["side"], out["top"] = max(out["side"], float(side.mean())), max(out["top"], float(top.mean()))
    out = {key: round(val, 4) for key, val in out.items()}
    out["pass"] = out["side"] <= WALL_LIMIT["side"] and out["top"] <= WALL_LIMIT["top"]
    return out


def read_volume(path, entry):
    """A stored volume PNG (a path, or the PNG bytes) as uint8 [frames, y, z, x, 3]."""
    import io

    from PIL import Image

    x, y, z = entry["size"]
    source = io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else path
    return np.asarray(Image.open(source).convert("RGB")).reshape(entry["frames"], y, z, x, 3)


def thumbnail(entry, png, height=128):
    """A small preview PNG of a stored volume: the middle frame seen from the side, each pixel the strongest
    voxel along the view (max projection), fire orange and smoke grey on a dark ground."""
    import io

    from PIL import Image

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


def curve(frames, target):
    """(g, k, peak) so that g * (v / peak) ** k has the target median and 90th percentile
    (0..255) over the voxels stored above 1/255. g is 0 for an empty channel."""
    values = np.concatenate([f.ravel() for f in frames])
    peak = float(values.max())
    if peak <= 0:
        return 0.0, 1.0, 1.0
    values = values[values > 1e-4 * peak] / peak
    median, high = target
    g, k = 1.0, 1.0
    for _ in range(16):
        occupied = values[g * values**k * 255 >= 1.5]
        if occupied.size < 2:
            break
        c50, c90 = np.percentile(occupied, [50, 90])
        if c50 < c90:
            k = float(np.clip(np.log(high / median) / np.log(c90 / c50), 1, 3))
        g = high / 255 / float(c90) ** k
    return g, k, peak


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


def histogram(frames):
    values = np.concatenate([f.ravel() for f in frames]) * 255
    occupied = values[values >= 1.5]
    if not occupied.size:
        return dict(occupied=0.0, p50=0.0, p90=0.0, p99=0.0, saturated=0.0)
    p50, p90, p99 = np.percentile(np.minimum(occupied, 255), [50, 90, 99])
    return dict(
        occupied=round(occupied.size / values.size, 4),
        p50=round(float(p50), 1),
        p90=round(float(p90), 1),
        p99=round(float(p99), 1),
        saturated=round(float((values >= 255).mean()), 4),
    )


def bake(folder, grid=None, frames=None, crop=True, glow=None, hot=0.0, keep_aspect=False, crop_level=0.02,
         soot_target=None, crop_mass=None, smoke=None):
    """Returns (atlas uint8 [frames * Y, X * Z, 3], manifest entry without file, report).
    keep_aspect grows the crop to the proportions of `grid` instead of stretching the gas;
    crop_level is the fraction of each channel's peak that counts as gas for the crop (higher
    values crop away faint wisps, which the edge fade then softens); crop_mass (e.g. 0.995)
    crops to the box that holds that share of every frame's gas instead; smoke (three
    multipliers of the smoke colour, default 1, 1, 1) goes into the manifest entry; soot_target replaces the
    reference (median, 90th percentile) of the soot channel, e.g. rise's (54, 123) for a
    smoke-only burst that should read lighter than blast's smoke."""
    meta, heat, soot = read_dump(folder, glow, hot)
    loop, burst = bool(meta["loop"]), not meta["loop"]
    domain = domain_contact(heat, soot)
    if crop:
        aspect = grid[1] / grid[0] if keep_aspect and grid else None
        box = crop_box(heat, soot, margin=max(2, round(heat[0].shape[2] * 7 / 64)), aspect=aspect, level=crop_level,
                       mass=crop_mass)
        heat, soot = [cut(h, *box) for h in heat], [cut(s, *box) for s in soot]
    nz, ny, nx = heat[0].shape
    if grid is None:
        width = nx + nx % 2
        grid = (width, ny + ny % 2, width)
    x, y, z = grid
    if x != z:
        raise ValueError("体积在 X 和 Z 上需要同样的格数")
    shape = (z, y, x)
    side_fade, top_fade, floor_fade = edge_fade(shape, parts=True)
    fade = side_fade * top_fade * floor_fade
    heat, soot = [resample(h, shape) for h in heat], [resample(s, shape) for s in soot]
    # Gas the fades remove, measured before them (informational; the check is wall_contact).
    loss = {}
    for part, f in (("side", side_fade), ("top", top_fade)):
        shares = []
        for channel in (heat, soot):
            total = sum(float(g.sum()) for g in channel)
            if total > 0:
                shares.append(sum(float((g * (1 - f)).sum()) for g in channel) / total)
        loss[part] = round(max(shares, default=0.0), 4)
    heat, soot = [h * fade for h in heat], [s * fade for s in soot]
    count = frames or len(heat)
    heat, soot = retime(heat, count, loop), retime(soot, count, loop)
    reference = REFERENCE[burst]
    heat_curve, soot_curve = curve(heat, reference["heat"]), curve(soot, soot_target or reference["soot"])
    heat = [heat_curve[0] * (h / heat_curve[2]) ** heat_curve[1] for h in heat]
    soot = [soot_curve[0] * (s / soot_curve[2]) ** soot_curve[1] for s in soot]
    atlas = np.stack([encode(h, s) for h, s in zip(heat, soot)]).reshape(count * y, z * x, 3)
    entry = dict(
        size=[x, y, z],
        frames=count,
        fps=round(meta["fps"] * count / meta["frames"], 3),
        burst=burst,
        fire=heat_curve[0] > 0,
    )
    from .vfx_volume import SMOKE_RANGE, valid_smoke

    smoke = [float(c) for c in (smoke if smoke is not None else (1, 1, 1))]
    if not valid_smoke(smoke):
        raise ValueError(f"smoke 需要三个 {SMOKE_RANGE[0]} 到 {SMOKE_RANGE[1]} 之间的数")
    entry["smoke"] = smoke
    report = dict(
        preset=meta.get("preset"),
        simulationGrid=meta.get("simulationGrid"),
        dumpShape=meta["shape"],
        crop=[nx, ny, nz],
        heatCurve=[round(v, 4) for v in heat_curve],
        sootCurve=[round(v, 4) for v in soot_curve],
        heat=histogram([np.clip(h, 0, 1) for h in heat]),
        soot=histogram([np.clip(s, 0, 1) for s in soot]),
        walls=wall_contact(atlas.reshape(count, y, z, x, 3)),
        fadeLoss=loss,
        domainWalls=domain,
    )
    return atlas, entry, report


PRESETS = Path(__file__).resolve().parents[1] / "src" / "vfxSim" / "presets.json"
SETTING_KEYS = dict(grid="grid", frames="frames", glow="glow", hot="hot", keepAspect="keep_aspect",
                    cropLevel="crop_level", cropMass="crop_mass", sootTarget="soot_target", smoke="smoke")


def preset_settings(folder):
    """Bake options the dump's solver preset asks for: the `volume` block of
    src/vfxSim/presets.json (grid, frames, glow, hot, keepAspect, cropLevel, sootTarget),
    as keyword arguments of bake(). Empty for an unknown preset or one without the block."""
    meta = json.loads((Path(folder) / "fields.json").read_text(encoding="utf8"))
    presets = json.loads(PRESETS.read_text(encoding="utf8")) if PRESETS.exists() else {}
    block = presets.get(meta.get("preset"), {}).get("volume", {})
    options = {SETTING_KEYS[k]: v for k, v in block.items() if k in SETTING_KEYS}
    for key in ("grid", "glow", "soot_target", "smoke"):
        if key in options:
            options[key] = tuple(options[key])
    return options


def write(folder, out, name=None, **options):
    """Write the PNG and return its manifest entry and the bake report."""
    from PIL import Image

    out = Path(out)
    name = name or out.stem
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
        raise ValueError("体积名称只能用小写字母、数字和下划线")
    atlas, entry, report = bake(folder, **options)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas).save(out, compress_level=9)
    return {name: {"file": out.name, **entry}}, report


def write_pack_asset(pack, name, png, entry, text):
    """Write a baked volume as an asset directory of the content pack (docs/PRESET_DELIVERY.md): payload.png,
    meta.json (the manifest entry without its file name; tier free, price 0) and thumb.png. `text` maps a locale
    to {name, description}; zh-CN and en are required, as the seed script requires them. Returns the directory."""
    from .vfx_volume import FAMILY

    for locale in ("zh-CN", "en"):
        if not (text.get(locale) or {}).get("name") or not text[locale].get("description"):
            raise ValueError(f"需要 {locale} 的名称和简介")
    meta = {k: v for k, v in entry.items() if k not in ("file", "about", "i18n")}
    folder = Path(pack) / FAMILY / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "payload.png").write_bytes(png)
    (folder / "thumb.png").write_bytes(thumbnail(entry, png))
    doc = dict(slug=name, family=FAMILY, tier="free", price=0, planFree=False, i18n=text, keywords=[], meta=meta,
               provenance=dict(source="AssetStudio gas solver bake (tools/vfx_sim, scripts/bake_vfx_volume.py)",
                               author="AssetStudio 官方团队"))
    (folder / "meta.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return folder
