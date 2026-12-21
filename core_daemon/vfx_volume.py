"""Volume tracks for engine packages, sampled exactly as src/vfxVolume.ts places its boxes.

Each volume layer has a fixed number of box groups and boxes per group. A group is one
pair of gas frames. Per 30 Hz sample and group: frame index, strength, amount, steps,
ignition, smoke cover, then x, y, z, yaw, width, height, depth per box in design radii.
Continuous frame indices are not wrapped, so players can interpolate across the loop seam.

Which gases exist: the two basic ones (rise, blast) ship in public/vfx/volume/ and need no account; every
other gas is a cloud preset of the family vfx_volume (docs/PRESET_DELIVERY.md) that preset_store downloads
after login and decrypts in memory. manifest(), library(), require(), gas_png() and gas_frames() are the one
place that answers what exists and whether this account can load it right now. Grid size and frame count of each
gas come from its entry: a bundled manifest line, or the `meta` of the catalogue asset.
"""

import contextlib
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image

from . import preset_store, vfx_design
from .i18n import tr
from .store import Problem

ROOT = Path(__file__).resolve().parents[1] / "public" / "vfx" / "volume"
FAMILY = "vfx_volume"
BASIC = ("rise", "blast")
# The entry keys a catalogue asset carries in its `meta` (its PNG is the payload; the file name is the slug).
ENTRY_KEYS = ("size", "frames", "fps", "burst", "fire", "smoke")
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
# Every manifest entry has `smoke`: three multipliers of its smoke colour (the march multiplies
# the smoke base colour by them), each within SMOKE_RANGE.
SMOKE_RANGE = (0.05, 3.0)
GROUP = 6
BOX = 7
tau = 2 * math.pi

PRESETS = dict(
    single=(1.02, 1.28, 1),
    cluster=(0.76, 1.1, 1),
    updraft=(1.48, 1.95, 6),
    plume=(3.3, 0.8, 10),
    drift=(6.1, 1.15, 9),
    burst=(2.6 / 0.85, 2 / 0.85, 7),
    cloud=(2.6 / 1.15, 2 / 1.15, 6),
)


def volume_layer(layer):
    if not layer.get("volume") or layer.get("texture"):
        return False
    if layer["shape"] == "flame":
        return layer["motion"] == "billow" or (
            layer["motion"] == "burn" and layer["layout"] in ("center", "radial", "grid")
        )
    return layer["shape"] == "mist" and layer["motion"] in (
        "billow",
        "updraft",
        "plume",
        "drift",
    )


def check_entry(name, entry):
    """Raise ValueError unless this entry can be decoded by all four runtimes."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("体积名称无效 " + str(name)[:40])
    size = entry.get("size") if isinstance(entry, dict) else None
    if (
        not isinstance(size, list)
        or len(size) != 3
        or any(type(n) is not int or not 2 <= n <= 256 for n in size)
        or size[0] * size[2] > 16384
        or not re.fullmatch(r"[a-z0-9_]+\.png", str(entry.get("file")))
        or type(entry.get("frames")) is not int
        or not 2 <= entry["frames"] <= 256
        or type(entry.get("fps")) not in (int, float)
        or not 0 < entry["fps"] <= 120
        or type(entry.get("burst")) is not bool
        or type(entry.get("fire", True)) is not bool
        or not valid_smoke(entry.get("smoke"))
    ):
        raise ValueError("体积清单条目无效 " + name)


def check_manifest(data):
    """Raise ValueError unless every entry can be decoded by all four runtimes."""
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("volumes"), dict):
        raise ValueError("体积清单格式无效")
    for name, entry in data["volumes"].items():
        check_entry(name, entry)
    for name in BASIC:
        if data["volumes"].get(name, {}).get("burst") != (name == "blast"):
            raise ValueError("体积清单缺少默认的 rise 或 blast")
    return data


def check_png(entry, png):
    """Raise ValueError unless these PNG bytes are the atlas of the entry: RGB, frames of X*Z by Y stacked."""
    width, height, depth = entry["size"]
    try:
        with Image.open(io.BytesIO(png)) as image:
            mode, size = image.mode, image.size
    except (OSError, ValueError) as exc:
        raise ValueError("体积图片无法读取") from exc
    if mode != "RGB" or size != (width * depth, entry["frames"] * height):
        raise ValueError(
            f"体积图片需要是 RGB、{width * depth}×{entry['frames'] * height}，实际 {mode} {size[0]}×{size[1]}"
        )


def valid_smoke(smoke):
    lo, hi = SMOKE_RANGE
    return (
        isinstance(smoke, (list, tuple))
        and len(smoke) == 3
        and all(type(c) in (int, float) and lo <= c <= hi for c in smoke)
    )


@lru_cache(maxsize=1)
def bundled():
    """Name -> entry of the volumes that ship in public/vfx/volume/ (rise and blast)."""
    return check_manifest(json.loads((ROOT / "manifest.json").read_text(encoding="utf8")))["volumes"]


def delivered():
    """Name -> (entry, catalogue item) of the vfx_volume presets this installation knows. Signed in: the catalogue
    (cached copy when offline). Signed out: the one the last account saw, so a design can still name its volume.
    The entry has file, size, frames, fps, burst, fire, smoke from the asset's `meta`, plus `asset`, the preset id."""
    items = preset_store.catalog(FAMILY) if preset_store.signed_in() else preset_store.remembered(FAMILY)
    out = {}
    for item in items:
        name, meta = item.get("slug"), item.get("meta")
        if not isinstance(name, str) or name in bundled() or not isinstance(meta, dict):
            continue
        entry = {"file": name + ".png", **{k: meta[k] for k in ENTRY_KEYS if k in meta}, "asset": item["id"]}
        check_entry(name, entry)
        out[name] = (entry, item)
    return out


_provisional = {}


@contextlib.contextmanager
def provisional(entries):
    """Volumes that are not in the catalogue yet (a content pack being checked before it is seeded), as if they
    shipped with the app: name -> entry with a file name. Only the checks of a design (check_layer, silent) see them;
    nothing can be exported against them."""
    for name, entry in entries.items():
        check_entry(name, entry)
    _provisional.update(entries)
    try:
        yield
    finally:
        for name in entries:
            _provisional.pop(name, None)


def manifest():
    """Name -> entry for every volume this installation knows, loadable now or not (see library for that)."""
    return {**bundled(), **_provisional, **{name: entry for name, (entry, _) in delivered().items()}}


def library():
    """The merged list the workshop and the AI tool text are built from, bundled volumes first:
    [{name, bundled, state, entry, i18n}]. state is available (loadable now: bundled, cached, or downloadable
    online), login (signed out), offline (not downloaded and the cloud is unreachable), licence (the signed licence
    is invalid, sign in online again) or locked (this account is not entitled)."""
    rows = [
        {"name": name, "bundled": True, "state": "available", "entry": entry, "i18n": entry.get("i18n") or {}}
        for name, entry in bundled().items()
    ]
    for name, (entry, item) in delivered().items():
        try:
            preset_store.licence()
            preset_store.check(entry["asset"])
            state = "available"
        except Problem as exc:
            state = {
                "AUTH_REQUIRED": "login",
                "OFFLINE_NOT_CACHED": "offline",
                "ONLINE_REQUIRED": "offline",
                "LICENCE_EXPIRED": "licence",
                "NOT_ENTITLED": "locked",
            }.get(exc.code)
            if state is None:
                raise
        rows.append(
            {"name": name, "bundled": False, "state": state, "entry": entry, "i18n": item.get("i18n") or {}}
        )
    return rows


def _named(name, exc):
    """The preset store's error (same status and code) with the volume named, so an export error says what is missing."""
    return Problem(
        exc.status,
        tr("体积数据「{name}」暂时无法使用：{reason}", name=name, reason=str(exc)),
        code=exc.code,
        extra={**exc.extra, "volume": name},
    )


def require(names):
    """Raise the preset store's error (AUTH_REQUIRED, LICENCE_EXPIRED, NOT_ENTITLED, OFFLINE_NOT_CACHED,
    PRESET_NOT_FOUND) unless every named volume can be loaded now. Bundled volumes always can. Nothing is
    downloaded here, and nothing is substituted: an export that needs a volume stops."""
    known = manifest()
    for name in sorted(set(names)):
        entry = known.get(name)
        if entry is not None and "asset" not in entry:
            continue
        asset = entry["asset"] if entry else f"{FAMILY}.{name}"
        try:
            preset_store.licence()
            preset_store.check(asset)
        except Problem as exc:
            raise _named(name, exc) from None


def agent_text():
    """The volume names and what each is for, as the AI tool text lists them. Built from library(), so adding a
    volume to the cloud needs no code change. Descriptions are the English ones."""

    def line(row):
        about = (row["i18n"].get("en") or {}).get("description") or row["name"]
        note = {"available": "", "login": " (needs sign-in)", "offline": " (not downloaded, offline)"}.get(
            row["state"], " (not available to this account)"
        )
        return f"{row['name']} {about}{note}"

    rows = library()
    loops = [line(r) for r in rows if not r["entry"]["burst"]]
    shots = [line(r) for r in rows if r["entry"]["burst"]]
    return (
        f"(looping: {'; '.join(loops)}. One-shot: {'; '.join(shots)}). "
        "A volume marked unavailable can be named, but exporting a design that uses it fails until the account can load it. "
    )


def kind(layer):
    return layer["volume"]


def check_layer(layer):
    """Validate the optional volume choice of a design layer. A volume that only exists behind a login is
    known from the catalogue this installation last saw; with no such memory the name cannot be checked and
    the preset store's AUTH_REQUIRED / OFFLINE_NOT_CACHED says why."""
    if "volume" not in layer:
        return
    name = layer["volume"]
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("未知体积数据 " + str(name)[:40])
    entry = manifest().get(name)
    if entry is None:
        try:
            require([name])
        except Problem as exc:
            if exc.code == "PRESET_NOT_FOUND":
                raise ValueError("未知体积数据 " + name) from None
            raise
        raise ValueError("未知体积数据 " + name)
    if not volume_layer(layer):
        raise ValueError("只有画成三维体积的火焰或烟雾图层能指定体积数据")
    if entry["burst"] != (layer["motion"] == "billow"):
        raise ValueError("单次爆发的图层（billow）需要单次体积，其他图层需要循环体积")
    if layer["shape"] == "flame" and not entry.get("fire", True):
        raise ValueError("该体积没有火焰数据，不能用于火焰图层")


def active(graph):
    d = graph["design"]
    return bool(d.get("spatial") and d.get("surface") == "flow") and any(
        layer["visible"] and volume_layer(layer) for layer in graph["layers"]
    )


def _profile(layer, count):
    motion = layer["motion"]
    if motion == "burn":
        return PRESETS["cluster" if count > 1 else "single"]
    if motion == "billow":
        return PRESETS["burst" if layer["shape"] == "flame" else "cloud"]
    if motion not in PRESETS:
        raise ValueError(f"Unsupported volume motion profile: {motion!r} (allowed: {', '.join(sorted(PRESETS))})")
    return PRESETS[motion]


def _clamp(x):
    return min(1.0, max(0.0, x))


def _smoothstep(x, lo, hi):
    # THREE.MathUtils.smoothstep(x, min, max)
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    x = (x - lo) / (hi - lo)
    return x * x * (3 - 2 * x)


def _round(x):
    # JavaScript Math.round
    return math.floor(x + 0.5)


def _fract(x):
    return x - math.floor(x)


def silent(graph):
    """Visible volume layers that never draw: no instance, or zero strength on every frame
    (opacity times the burst window from the hit to the end). The design check reports
    them as not seen; exports draw nothing for them, like the workshop."""
    if not active(graph):
        return []
    try:
        drawn = {t["id"] for t in tracks(graph, [1.0, 1.0, 1.0])}
    except Problem as exc:
        if exc.code in {"AUTH_REQUIRED", "LICENCE_EXPIRED", "NOT_ENTITLED", "OFFLINE_NOT_CACHED", "ONLINE_REQUIRED", "PRESET_NOT_FOUND"}:
            return []
        raise
    return [l["id"] for l in graph["layers"] if l["visible"] and volume_layer(l) and l["id"] not in drawn]


def tracks(graph, color, power=1.0):
    """Volume layers of a validated design graph. color is the linear item colour."""
    from .vfx_export import curve, integrated_rate

    d = graph["design"]
    if not active(graph):
        return []
    require({kind(l) for l in graph["layers"] if l["visible"] and volume_layer(l)})
    entries = manifest()
    end, loop, seed = d["frames"], d["loop"], d["seed"]
    event = d.get("event", 0)
    times = [f / 30 for f in range(end + 1)]
    layers = graph["layers"]
    values, elapsed, spins = {}, {}, {}
    for index, layer in enumerate(layers):
        if layer["visible"] and volume_layer(layer):
            node = layer["nodes"][0]
            values[index] = {
                key: curve(node, key, 1, 0)[: end + 1] for key in vfx_design.LIMITS
            }
            elapsed[index] = integrated_rate(times, values[index]["speed"])
            spins[index] = integrated_rate(times, values[index]["spin"])

    result = []
    for index, v in values.items():
        layer = layers[index]
        fire = layer["shape"] == "flame"
        burst = layer["motion"] == "billow"
        band = fire and not burst and layer["layout"] != "center"
        ring = layer["layout"] == "radial"
        order = index
        rows = []
        for f in range(end + 1):
            # A loop shows frame 0 again at its end. Rates keep running so frame
            # indices and turns stay continuous across the seam.
            j = 0 if loop and f == end else f
            n = v["count"][j]
            row = []
            rows.append(row)
            if not n:
                continue
            strength = _clamp(power * v["opacity"][j])
            if burst:
                progress = _clamp((j - event) / (end - event))
                strength *= _smoothstep(progress, 0, 0.045) * (
                    1 - _smoothstep(progress, 0.65, 1)
                )
            size = v["size"][j]
            spin = spins[index][f]
            phase = elapsed[index][f] * 30 / end
            if loop:
                correction = f / end - math.sin(tau * f / end) / tau
                last = spins[index][end]
                spin += (_round(last / tau) * tau - last) * correction
                turns = elapsed[index][end] * 30 / end
                phase += (_round(turns) - turns) * correction
            entry = entries[kind(layer)]
            count = entry["frames"]
            age = 0.0
            if burst:
                age = _clamp(
                    (elapsed[index][j] - elapsed[index][event])
                    * 30
                    / ((end - event) * (2 if fire else 1))
                )
            m = (
                min(n, 16 if ring else 9)
                if band
                else min(n, 6)
                if fire and not burst
                else 1
            )
            groups = min(m, 6 if ring else 3) if band else m
            sx, sy, reference = _profile(layer, n)
            width, height = sx * size, sy * size
            ignition = layer.get("ignition", 0.0)
            cover = layer.get("smokeCover", 0.0)
            amount = math.sqrt(n / (reference * m)) * (0.73 if band else 1)
            steps = 44 if band else 60 if m > 1 else 108 if fire else 78
            for i in range(groups):
                start, stop = (i * m) // groups, ((i + 1) * m) // groups
                frame = (
                    age * (count - 1)
                    if burst
                    else (phase + seed * 0.137 + index * 0.173 + i * 0.381966) * count
                )
                boxes = []
                for k in range(start, stop):
                    if band:
                        angle = tau * k / m
                        pulse = tau * (
                            phase + _fract(k * 0.754877 + index * 0.173 + seed * 0.137)
                        )
                        tall = size * (
                            1.09 + 0.16 * math.sin(pulse) + 0.11 * math.sin(2 * pulse + k)
                        )
                        boxes.append(
                            (
                                0.73 * math.sin(angle) if ring else 1.65 * ((k + 0.5) / m - 0.5),
                                tall * 0.5,
                                -0.73 * math.cos(angle) if ring else 0.12 * math.sin(3 * angle),
                                spin + (-angle if ring else 0) + 0.2 * math.sin(pulse),
                                size * (0.57 if ring else 0.51),
                                tall,
                                size * 0.38,
                            )
                        )
                    else:
                        boxes.append(
                            (
                                0.9 * ((k + 0.5) / m - 0.5) if m > 1 else 0,
                                height * 0.5,
                                0.18 * math.cos(2 * tau * k / m) if m > 1 else 0,
                                spin + seed * 2.4 + (0 if burst else index * 1.618),
                                width,
                                height,
                                width,
                            )
                        )
                row.append(((frame, strength, amount, steps, ignition, cover), boxes))
        groups = max(len(row) for row in rows)
        # A volume whose strength is zero on every frame draws nothing (silent(): a
        # burst whose opacity curve has ended before the hit, for example).
        if not groups or not any(head[1] > 0 for row in rows for head, _ in row):
            continue
        boxes = max(len(b) for row in rows for _, b in row)
        samples = []
        for row in rows:
            for g in range(groups):
                head, placed = row[g] if g < len(row) else ((0, 0, 0, 0, 0, 0), [])
                samples += [round(x, 5) for x in head]
                for b in range(boxes):
                    samples += [round(x, 5) for x in placed[b]] if b < len(placed) else [0] * BOX
        tone = layer["tone"]
        entry = entries[kind(layer)]
        result.append(
            dict(
                id=layer["id"],
                index=index,
                order=order,
                gas=kind(layer),
                grid=entry["size"],
                gasFrames=entry["frames"],
                fire=fire,
                burst=burst,
                fogBank=layer["motion"] in ("plume", "drift"),
                band=band,
                smoke=[round(float(c), 6) for c in entry["smoke"]],
                tint=[round(c, 6) for c in vfx_design.tone_color(tone, color)],
                groups=groups,
                boxes=boxes,
                samples=samples,
            )
        )
    return result


def gas_png(name):
    """The atlas PNG of a volume. A delivered one is downloaded when needed and decrypted in memory."""
    entry = manifest()[name]
    if "asset" in entry:
        try:
            return preset_store.open(entry["asset"])
        except Problem as exc:
            raise _named(name, exc) from None
    return (ROOT / entry["file"]).read_bytes()


def gas_frames(name):
    """One (X * Z) x Y strip per frame: Z tiles of X x Y, tile index is Z."""
    entry = manifest()[name]
    return _strips(gas_png(name), tuple(entry["size"]), entry["frames"])


@lru_cache(maxsize=2)
def _strips(png, size, frames):
    width, height, depth = size
    with Image.open(io.BytesIO(png)) as image:
        image.load()
        if image.mode != "RGB" or image.size != (width * depth, frames * height):
            raise ValueError("Invalid volume grid")
        strips = []
        for f in range(frames):
            out = io.BytesIO()
            image.crop((0, f * height, width * depth, (f + 1) * height)).save(
                out, format="PNG", compress_level=6
            )
            strips.append(out.getvalue())
        return tuple(strips)


def noise():
    """The workshop's 32^3 RGBA detail lattice, byte for byte (src/vfxVolume.ts fineScale)."""
    state = 7197
    data = bytearray(32**3 * 4)
    for i in range(len(data)):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        data[i] = state >> 24
    return bytes(data)


@lru_cache(maxsize=1)
def noise_tiles():
    """Unreal layout: 32 tiles of 32 x 32 left to right, tile index is the third axis."""
    data = noise()
    # Voxel (s, t, r) lives at ((r * 32 + t) * 32 + s) * 4. Put r in the tile, t in the row.
    pixels = bytearray(len(data))
    for r in range(32):
        for t in range(32):
            src = (r * 32 + t) * 128
            dst = (t * 1024 + r * 32) * 4
            pixels[dst : dst + 128] = data[src : src + 128]
    out = io.BytesIO()
    Image.frombytes("RGBA", (1024, 32), bytes(pixels)).save(out, format="PNG")
    return out.getvalue()
