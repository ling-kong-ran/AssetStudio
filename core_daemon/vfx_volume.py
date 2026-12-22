"""Gas recordings a volume layer can play.

Which gases exist: the two basic ones (rise, blast) ship in public/vfx/volume/ and need no account; every
other gas is a cloud preset of the family vfx_volume (docs/PRESET_DELIVERY.md) that preset_store downloads
after login and decrypts in memory. manifest(), library(), require() and gas_png() are the one
place that answers what exists and whether this account can load it right now. Grid size and frame count of each
gas come from its entry: a bundled manifest line, or the `meta` of the catalogue asset.
"""

import contextlib
import io
import json
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image

from . import preset_store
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
    shipped with the app: name -> entry with a file name. Only the checks of a design see them; nothing can be exported
    against them."""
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


def gas_png(name):
    """The atlas PNG of a volume. A delivered one is downloaded when needed and decrypted in memory."""
    entry = manifest()[name]
    if "asset" in entry:
        try:
            return preset_store.open(entry["asset"])
        except Problem as exc:
            raise _named(name, exc) from None
    return (ROOT / entry["file"]).read_bytes()

