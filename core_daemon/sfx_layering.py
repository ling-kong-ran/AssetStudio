"""Sound design by layering recorded sources (numpy/scipy only).

A recipe for a sound class names the layers it needs (a whoosh body, a metallic ring, a low thump, an
air tail ...) and how each is chosen from the source library and shaped: tags and measured features
pick candidates, transients are aligned, pitch moves by resampling, each layer gets its envelope and EQ,
the bus gets a tilt EQ, transient shaping and, where the class calls for it, compression. The mix is
then mastered and gated. Seeds vary picks, pitch, timing and level, giving round-robin sets.

The library is abstract: `SourceLibrary` reads a manifest and loads entries. The shipped product has none
until the server delivers one; a development library is a directory of WAV files indexed by
`index_directory`, named by ASSET_STUDIO_SFX_LIBRARY. There is no time stretching: layer lengths are set by
the resampling pitch shift and envelopes, so attacks are never smeared by a stretch."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy import signal

from . import sfx_master, sfx_quality
from .sfx_classes import SOUND_CLASSES, classify, is_loop

SR = sfx_master.MASTER_RATE
MANIFEST = "manifest.json"
LIBRARY_ENV = "ASSET_STUDIO_SFX_LIBRARY"
DEFAULT_PARAMS = {"weight": 50.0, "brightness": 0.0, "tightness": 50.0, "distance": 0.0}
PARAM_LIMITS = {"weight": (0.0, 100.0), "brightness": (-100.0, 100.0), "tightness": (0.0, 100.0), "distance": (0.0, 100.0)}


class SourceUnavailable(Exception):
    """No library, or no sources for a required layer. `code` is no_library or no_sources."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


# ---------------------------------------------------------------------------
# Source library
# ---------------------------------------------------------------------------

# File-name words -> tags. Kenney/OGA names are camelCase or snake_case with a numeric suffix.
_TAG_WORDS: dict[str, tuple[str, ...]] = {
    "footstep": ("footstep",), "footsteps": ("footstep",), "step": ("footstep",),
    "concrete": ("stone",), "stone": ("stone",), "stones": ("stone", "debris"), "grass": ("grass",), "snow": ("snow",),
    "wood": ("wood",), "wooden": ("wood",), "plank": ("wood",), "carpet": ("carpet",),
    "swish": ("whoosh",), "swishes": ("whoosh",), "whoosh": ("whoosh",), "sword": ("blade",), "blade": ("blade",),
    "knife": ("blade",), "slice": ("blade",), "clash": ("clash", "metal"), "punch": ("punch", "flesh"),
    "soft": ("soft", "thump"), "hit": ("hit",), "impact": ("impact",), "metal": ("metal",), "plate": ("metal", "plate"),
    "bell": ("bell", "ring"), "tin": ("metal",), "mining": ("stone", "debris"), "glass": ("glass",),
    "explosion": ("explosion",), "crunch": ("crunch",), "low": ("low",), "frequency": ("low",),
    "spell": ("spell",), "fire": ("fire",), "thruster": ("fire", "roar"), "force": ("energy",), "field": ("energy",),
    "engine": ("engine",), "circular": ("engine",), "laser": ("laser",), "shot": ("shot",), "pistol": ("shot", "pistol"),
    "magnum": ("shot", "pistol"), "mosin": ("shot", "rifle"), "sks": ("shot", "rifle"), "cz": ("shot", "pistol"),
    "shotty": ("shot", "shotgun"), "black": ("powder",), "powder": ("powder", "shot"), "click": ("click",),
    "select": ("click",), "switch": ("click", "switch"), "tick": ("click",), "toggle": ("click",), "coins": ("coin",),
    "coin": ("coin",), "gem": ("gem",), "latch": ("latch", "metal"), "lock": ("latch",), "creak": ("creak", "wood"),
    "cloth": ("cloth",), "belt": ("leather",), "leather": ("leather",), "handle": ("handle",), "chain": ("chain", "metal"),
    "ambience": ("ambience",), "splash": ("water",), "heavy": ("heavy",), "medium": ("medium",), "light": ("light",),
    "large": ("heavy",), "small": ("light",), "draw": ("draw",), "item": ("item",), "pluck": ("pluck",),
    "confirmation": ("ui", "confirm"), "error": ("ui", "error"), "back": ("ui",), "close": ("ui",), "open": ("ui",),
    "drop": ("ui",), "glitch": ("ui", "glitch"), "maximize": ("ui",), "minimize": ("ui",), "question": ("ui",),
    "scroll": ("ui",), "scratch": ("ui",), "bong": ("ui",), "door": ("door",), "slam": ("slam", "wood"),
    "spring": ("spring",), "gong": ("bell", "ring"), "dishes": ("glass", "dishes"), "creature": ("creature",),
}


def _words(name: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return [w for w in re.split(r"[^a-zA-Z]+", s.casefold()) if w]


def tags_for(path: str) -> list[str]:
    # Only the file name: pack folders ("impact-sounds") would tag every file in them. An interface pack
    # is the exception, its "glass" or "switch" are UI sounds.
    tags = {t for w in _words(Path(path).stem) for t in _TAG_WORDS.get(w, ())}
    if any("interface" in part.casefold() for part in Path(path).parts[:-1]):
        tags.add("ui")
    return sorted(tags)


def _features(x: np.ndarray, sr: int) -> dict[str, Any]:
    m = sfx_quality.measure(x, sr)
    if m.get("silent"):
        return {"silent": True}
    ev = m["eventTimesSec"]
    return {"lengthSec": m["eventLengthSec"], "lufsM": m["lufsMMax"], "truePeakDb": m["truePeakDb"],
            "crestDb": m["crestDb"], "centroidHz": m["centroidHz"], "events": m["events"],
            "onsetSec": ev[0] if ev else 0.0, "channels": m["channels"], "sampleRate": sr}


def index_directory(root: str | Path) -> dict[str, Any]:
    """Write manifest.json for a directory of WAV files: tags from names, class guess, measured features."""
    root = Path(root)
    entries = []
    for p in sorted(root.rglob("*.wav")):
        rel = p.relative_to(root).as_posix()
        try:
            x, sr = sfx_master.read_wav(p)
        except ValueError:
            continue
        f = _features(x, sr)
        if f.get("silent"):
            continue
        tags = tags_for(rel)
        guess = classify(" ".join(_words(Path(rel).stem))) or {}
        weight = "heavy" if "heavy" in tags else "light" if "light" in tags else "medium"
        entries.append({"id": hashlib.sha1(rel.encode()).hexdigest()[:12], "file": rel, "tags": tags,
                        "class": guess.get("soundClass", ""), "material": guess.get("material", ""), "weight": weight, **f})
    manifest = {"schema": "assetstudio.sfx_sources.v1", "count": len(entries), "entries": entries}
    (root / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


class SourceLibrary:
    """Entries with tags and features; `load` returns float frames at the library's rate."""

    def __init__(self, entries: list[dict[str, Any]], name: str = ""):
        self.entries = entries
        self.name = name
        self._cache: dict[str, tuple[np.ndarray, int]] = {}

    def load(self, entry: dict[str, Any]) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def find(self, all_tags=(), any_tags=(), none_tags=()) -> list[dict[str, Any]]:
        return [e for e in self.entries if set(all_tags) <= set(e["tags"])
                and (not any_tags or set(any_tags) & set(e["tags"])) and not set(none_tags) & set(e["tags"])]


class DirectoryLibrary(SourceLibrary):
    def __init__(self, root: Path):
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        super().__init__(list(manifest.get("entries") or []), name=root.name)
        self.root = root

    def load(self, entry):
        key = entry["id"]
        if key not in self._cache:
            path = (self.root / entry["file"]).resolve()
            if self.root.resolve() not in path.parents:
                raise ValueError("source outside the library")
            self._cache[key] = sfx_master.read_wav(path)
        return self._cache[key]


_LIBRARY: tuple[str, SourceLibrary | None] | None = None


def library() -> SourceLibrary | None:
    """The configured source library, or None (the shipped state until the server library exists)."""
    global _LIBRARY
    root = os.environ.get(LIBRARY_ENV, "").strip()
    if _LIBRARY is not None and _LIBRARY[0] == root:
        return _LIBRARY[1]
    lib = None
    if root and (Path(root) / MANIFEST).is_file():
        try:
            lib = DirectoryLibrary(Path(root))
        except (OSError, ValueError):
            lib = None
    _LIBRARY = (root, lib)
    return lib


def status() -> dict[str, Any]:
    lib = library()
    return {"configured": lib is not None, "sources": len(lib.entries) if lib else 0, "name": lib.name if lib else "",
            "impulseResponses": len(lib.find(all_tags=("ir",))) if lib else 0}


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------

def _L(role, any_tags=(), *, all_tags=(), none=(), gain=0.0, pitch=0.0, jitter=0.6, offset=0.0, align="onset",
       hp=None, lp=None, max_ms=None, required=False, prefer=None, decay=False) -> dict[str, Any]:
    return {"role": role, "any": tuple(any_tags), "all": tuple(all_tags), "none": tuple(none), "gainDb": gain,
            "pitchSt": pitch, "jitterSt": jitter, "offsetMs": offset, "align": align, "hp": hp, "lp": lp,
            "maxMs": max_ms, "required": required, "prefer": prefer or {}, "decay": decay}


def recipe(sound_class: str, material: str, weight: str) -> dict[str, Any]:
    """Layers, bus options and pitch policy for a class. Gains are relative to the anchor (first) layer."""
    heavy, light = weight == "heavy", weight == "light"
    w = 1.0 if heavy else -1.0 if light else 0.0
    if sound_class == "swing":
        # Listeners heard an added metallic ring on an air swing as a sword being drawn: no ring layer.
        # A recorded blade swish is the body; plain swishes read as filtered noise.
        layers = [_L("body", ("blade", "whoosh"), none=("ambience", "clash", "draw", "slice"), pitch=-3 * w,
                     required=True, align="peak", prefer={"lengthSec": (0.08, 0.9), "tags": ("blade",)}, max_ms=800)]
        if heavy:
            layers += [_L("low", ("thump",), all_tags=("soft",), gain=-8, pitch=-4, lp=220, max_ms=260, align="peak"),
                       _L("air", ("whoosh",), none=("ambience",), gain=-11, pitch=-7, lp=2500, offset=45, align="peak",
                          prefer={"lengthSec": (0.08, 0.6)}, decay=True)]
        return {"layers": layers, "comp": False}
    if sound_class == "impact":
        if material == "metal":
            # A good clash recording carries its own ring; layered plates and bells made it worse by ear.
            layers = [_L("body", ("clash",), required=True, pitch=-2 * w)]
            if heavy:
                layers.append(_L("low", ("metal",), all_tags=("impact", "heavy"), gain=-10, lp=400, max_ms=300))
        elif material in ("wood", "stone"):
            tag = "wood" if material == "wood" else "stone"
            layers = [_L("body", (tag,), all_tags=("impact",), required=True, pitch=-2 * w),
                      _L("low", ("thump",), all_tags=("soft",), gain=-8 if heavy else -14, lp=250, max_ms=300)]
        else:
            layers = [_L("body", ("punch",), required=True, pitch=-2 * w,
                         prefer={"tags": ("heavy",) if heavy else ("medium",)}),
                      _L("low", ("thump",), all_tags=("soft",), gain=-4 if heavy else -9, lp=260, max_ms=350),
                      _L("crack", ("hit",), none=("impact",), gain=-12, hp=1800, max_ms=120),
                      _L("cloth", ("cloth",), gain=-18, hp=400, max_ms=250, decay=True)]
        return {"layers": layers, "comp": False}
    if sound_class == "explosion":
        return {"layers": [_L("body", ("crunch",), all_tags=("explosion",), required=True, pitch=-2 * w),
                           _L("low", ("low",), all_tags=("explosion",), gain=-3 if heavy else -7, lp=180, pitch=-2 * w),
                           _L("crack", ("explosion",), none=("crunch", "low"), gain=-6, hp=600),
                           _L("debris", ("debris",), gain=-14, offset=140, hp=300, decay=True)], "comp": True}
    if sound_class == "cast":
        tags = {"fire": ("fire",), "ice": ("glass",), "lightning": ("energy",), "holy": ("bell",)}.get(material, ("spell",))
        return {"layers": [_L("body", ("spell",), all_tags=("fire",) if material == "fire" else (), required=True, pitch=-1.5 * w),
                           _L("roar", ("roar",) if material == "fire" else tags, gain=-9, lp=6000, max_ms=900, decay=True),
                           _L("tail", ("fire",) if material == "fire" else tags,
                              none=("spell", "roar"), gain=-16, offset=120, max_ms=700, decay=True)], "comp": True}
    if sound_class == "charge":
        return {"layers": [_L("body", ("energy",), required=True, pitch=-2 * w),
                           _L("rise", ("engine",), gain=-8, max_ms=900, decay=False),
                           _L("sparkle", ("spell",), none=("fire",), gain=-10, hp=1500, offset=250, decay=True)],
                "comp": True, "glide": ("rise", 0.75, 1.6)}
    if sound_class in ("footstep", "land"):
        surface = {"stone": "stone", "dirt": "stone", "metal": "stone", "water": "stone"}.get(material, material) or "stone"
        layers = [_L("body", ("footstep",), all_tags=("footstep", surface) if surface in ("stone", "grass", "wood", "snow", "carpet") else ("footstep",),
                     none=("ambience",), required=True, pitch=-1.5 * w, jitter=0.8,
                     prefer={"lengthSec": (0.03, 0.30)}, max_ms=300 if sound_class == "footstep" else 600)]
        if material == "metal":
            layers.append(_L("ring", ("metal",), all_tags=("impact", "light"), gain=-12, hp=1200, max_ms=200, decay=True))
        if material == "water":
            layers.append(_L("splash", ("water",), gain=-6, max_ms=400, decay=True))
        if heavy or sound_class == "land":
            layers.append(_L("low", ("thump",), all_tags=("soft",), gain=-6 if sound_class == "land" else -12, lp=180,
                             pitch=-3, max_ms=250))
            layers.append(_L("gear", ("leather", "cloth"), gain=-20, hp=600, offset=15, max_ms=200, decay=True))
        return {"layers": layers, "comp": False}
    if sound_class == "shot":
        if material == "laser":
            return {"layers": [_L("body", ("laser",), required=True, pitch=-2 * w)], "comp": False}
        return {"layers": [_L("body", ("shot",), none=("shotgun",) if material != "shotgun" else (), required=True,
                              pitch=-2 * w, prefer={"lengthSec": (0.15, 2.5), "tags": ("rifle",) if heavy or material == "rifle" else ("pistol",)}),
                           _L("low", ("low",), all_tags=("explosion",), gain=-8 if heavy else -16, lp=140, max_ms=600, decay=True)],
                "comp": False}
    if sound_class == "ui_click":
        return {"layers": [_L("body", ("click",), none=("chain", "latch"), required=True, jitter=0.4, max_ms=140,
                              prefer={"lengthSec": (0.01, 0.12)}),
                           _L("sparkle", ("glass",), none=("impact",), gain=-16, hp=4000, max_ms=120, decay=True)],
                "comp": False}
    if sound_class == "pickup":
        return {"layers": [_L("body", ("coin",), required=True, jitter=0.5, max_ms=700, decay=True),
                           _L("sparkle", ("gem", "bell"), none=("impact",), gain=-10, hp=2500, max_ms=600, decay=True)],
                "comp": False}
    if sound_class == "shatter":
        # Interface "glass" pings are UI sounds, not breaking glass.
        return {"layers": [_L("hit", ("glass",), all_tags=("impact",), none=("ui",), required=True, pitch=-1.5 * w),
                           _L("body", ("glass", "dishes"), none=("impact", "ui"), gain=-2, offset=6),
                           _L("sparkle", ("dishes", "glass"), none=("impact", "ui"), gain=-12, hp=3000, offset=70)],
                "comp": False}
    if sound_class == "mechanism":
        # A UI click on top of a latch sounded boxy; only heavy levers get a low layer.
        layers = [_L("body", ("latch",), required=True, pitch=-2 * w)]
        if heavy:
            layers.append(_L("low", ("metal",), all_tags=("impact", "heavy"), gain=-10, lp=400, max_ms=250))
        return {"layers": layers, "comp": False}
    if sound_class == "roll":
        return {"layers": [_L("body", ("cloth",), required=True, jitter=0.8),
                           _L("gear", ("leather",), gain=-8, offset=60, decay=True)], "comp": False}
    if sound_class == "ambience":
        return {"layers": [_L("body", ("ambience",) if material == "dungeon" else ("fire",), required=True, jitter=0.0)],
                "comp": False}
    raise KeyError(sound_class)


# ---------------------------------------------------------------------------
# DSP
# ---------------------------------------------------------------------------

def pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    """Resampling pitch shift: pitch and length change together, like varispeed, without smearing."""
    if abs(semitones) < 0.01:
        return x
    r = Fraction(2 ** (-semitones / 12)).limit_denominator(240)
    return signal.resample_poly(x, r.numerator, r.denominator, axis=0)


def glide(x: np.ndarray, start: float, end: float) -> np.ndarray:
    """Time-varying resampling: the playback rate moves from `start` to `end` (a rising charge)."""
    n_out = int(len(x) / ((start + end) / 2))
    rate = np.linspace(start, end, n_out)
    pos = np.concatenate([[0.0], np.cumsum(rate)[:-1]])
    pos = pos[pos < len(x) - 1]
    idx = np.arange(len(x))
    return np.stack([np.interp(pos, idx, x[:, c]) for c in range(x.shape[1])], axis=1)


def _biquad_shelf(kind: str, f0: float, gain_db: float, sr: int) -> np.ndarray:
    a = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / sr
    alpha = math.sin(w0) / 2 * math.sqrt(2)
    c, sa = math.cos(w0), 2 * math.sqrt(a) * alpha
    if kind == "low":
        b = [a * ((a + 1) - (a - 1) * c + sa), 2 * a * ((a - 1) - (a + 1) * c), a * ((a + 1) - (a - 1) * c - sa)]
        d = [(a + 1) + (a - 1) * c + sa, -2 * ((a - 1) + (a + 1) * c), (a + 1) + (a - 1) * c - sa]
    else:
        b = [a * ((a + 1) + (a - 1) * c + sa), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - sa)]
        d = [(a + 1) - (a - 1) * c + sa, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - sa]
    return np.array([*(np.array(b) / d[0]), 1.0, d[1] / d[0], d[2] / d[0]])


def tilt(x: np.ndarray, db: float, pivot: float = 1000.0) -> np.ndarray:
    """Brightness as a real tilt: shelves at the pivot, lows down and highs up by half the amount each."""
    if abs(db) < 0.05:
        return x
    sos = np.vstack([_biquad_shelf("low", pivot / 2, -db / 2, SR), _biquad_shelf("high", pivot * 2, db / 2, SR)])
    return signal.sosfilt(sos, x, axis=0)


def _filter(x: np.ndarray, hp: float | None, lp: float | None) -> np.ndarray:
    if hp:
        x = signal.sosfilt(signal.butter(2, hp, "highpass", fs=SR, output="sos"), x, axis=0)
    if lp and lp < SR / 2 * 0.95:
        x = signal.sosfilt(signal.butter(2, lp, "lowpass", fs=SR, output="sos"), x, axis=0)
    return x


def _onepole(x: np.ndarray, ms: float) -> np.ndarray:
    a = math.exp(-1.0 / (ms * 0.001 * SR))
    return signal.lfilter([1 - a], [1, -a], x)


def transient_shape(x: np.ndarray, amount_db: float) -> np.ndarray:
    """Boost (or soften) attacks by the difference of a fast and a slow envelope, up to amount_db."""
    if abs(amount_db) < 0.1:
        return x
    e = np.abs(x).max(axis=1)
    fast, slow = _onepole(e, 1.0), _onepole(e, 25.0)
    diff = np.clip(20 * np.log10((fast + 1e-9) / (slow + 1e-9)), 0, 12) / 12
    return x * (10 ** (amount_db * diff / 20))[:, None]


def compress(x: np.ndarray, ratio: float = 2.5, threshold_db: float = -16.0, window_ms: float = 30.0) -> np.ndarray:
    """Gentle RMS bus compression; the 30 ms detector lets attacks through before it acts."""
    p = _onepole((x ** 2).mean(axis=1), window_ms)
    lvl = 10 * np.log10(p + 1e-12) - 10 * np.log10(p.max() + 1e-12)
    gr = np.minimum(0, (lvl - threshold_db) * (1 / ratio - 1))
    return x * (10 ** (gr / 20))[:, None]


def _onset(x: np.ndarray, mode: str) -> int:
    mono = x.mean(axis=1)
    if mode == "peak":
        fr = int(0.005 * SR)
        n = max(1, len(mono) // fr)
        env = np.sqrt((mono[: n * fr].reshape(n, fr) ** 2).mean(axis=1)) if n * fr else np.abs(mono)
        return int(np.argmax(env)) * fr
    ev = sfx_quality.detect_events(mono, SR)
    if ev:
        return int(ev[0] * SR)
    hot = np.flatnonzero(np.abs(mono) > np.abs(mono).max() * 0.3)
    return int(hot[0]) if hot.size else 0


def _fade_to(x: np.ndarray, max_ms: float | None) -> np.ndarray:
    if not max_ms:
        return x
    n = int(max_ms * 0.001 * SR)
    if len(x) <= n:
        return x
    x = x[:n].copy()
    f = int(n * 0.35)
    x[-f:] *= (0.5 + 0.5 * np.cos(np.linspace(0, math.pi, f)))[:, None]
    return x


def _stereo(x: np.ndarray) -> np.ndarray:
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _score(entry: dict[str, Any], spec: dict[str, Any], weight: str) -> float:
    s = 0.0
    lo_hi = spec["prefer"].get("lengthSec")
    if lo_hi and not lo_hi[0] <= entry.get("lengthSec", 0) <= lo_hi[1]:
        s -= 2.0
    for t in spec["prefer"].get("tags", ()):
        s += 1.0 if t in entry["tags"] else 0.0
    if weight in entry["tags"]:
        s += 0.5
    if entry.get("events", 1) > 1 and spec["role"] in ("body", "hit"):
        s -= 1.0
    return s


def _pick(lib: SourceLibrary, spec: dict[str, Any], weight: str, rng: np.random.Generator, variation: int,
          used: set[str]) -> dict[str, Any] | None:
    cands = [e for e in lib.find(spec["all"], spec["any"], spec["none"]) if e["id"] not in used]
    if not cands:
        return None
    scored = sorted(cands, key=lambda e: (-_score(e, spec, weight), e["id"]))
    best = _score(scored[0], spec, weight)
    top = [e for e in scored if _score(e, spec, weight) >= best - 0.5][:8]
    order = rng.permutation(len(top))
    return top[int(order[variation % len(top)])]


def clamp_params(params: dict[str, Any] | None) -> dict[str, float]:
    out = dict(DEFAULT_PARAMS)
    for k, (lo, hi) in PARAM_LIMITS.items():
        try:
            out[k] = float(min(hi, max(lo, float((params or {}).get(k, out[k])))))
        except (TypeError, ValueError):
            pass
    return out


def render(sound_class: str, *, material: str = "", weight: str = "medium", params: dict[str, Any] | None = None,
           layers: dict[str, Any] | None = None, seed: int = 0, variation: int = 0, duration_sec: float | None = None,
           lib: SourceLibrary | None = None) -> dict[str, Any]:
    """One take. `layers` holds the user's per-role overrides: {"role": {"gainDb", "enabled", "offsetMs"}}."""
    lib = lib or library()
    if lib is None:
        raise SourceUnavailable("no_library")
    if sound_class not in SOUND_CLASSES:
        raise KeyError(sound_class)
    p = clamp_params(params)
    # Weight is a knob too: it moves the request's weight class and the pitch of every layer.
    eff_weight = weight if weight in ("light", "heavy") else ("heavy" if p["weight"] >= 75 else "light" if p["weight"] <= 25 else "medium")
    rec = recipe(sound_class, material, eff_weight)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, variation])
    weight_st = -(p["weight"] - 50) / 50 * 2.5
    tight = p["tightness"] / 100
    dist = p["distance"] / 100
    used: set[str] = set()
    placed: list[dict[str, Any]] = []
    warnings: list[str] = []
    for spec in rec["layers"]:
        ov = (layers or {}).get(spec["role"]) or {}
        if ov.get("enabled") is False:
            continue
        entry = _pick(lib, spec, eff_weight, rng, variation, used)
        if entry is None:
            if spec["required"]:
                raise SourceUnavailable("no_sources", f"{sound_class}:{spec['role']}")
            warnings.append(f"missing_layer:{spec['role']}")
            continue
        used.add(entry["id"])
        x, sr = lib.load(entry)
        x = _stereo(sfx_master.resample(sfx_quality.as_frames(x), sr, SR))
        x = sfx_master.trim_lead(x, SR)
        st = spec["pitchSt"] + weight_st + float(rng.uniform(-spec["jitterSt"], spec["jitterSt"]))
        x = pitch_shift(x, st)
        if rec.get("glide") and rec["glide"][0] == spec["role"]:
            x = glide(x, rec["glide"][1], rec["glide"][2])
        # Tightness shortens decaying layers: the cap shrinks from 100 % to 40 % of the recipe's length.
        cap = spec["maxMs"]
        if spec["decay"] and cap:
            cap = cap * (1.3 - 0.9 * tight)
        x = _fade_to(x, cap)
        x = _filter(x, spec["hp"], spec["lp"])
        # Library files are often cut short above their noise floor: never let a layer stop dead in the mix.
        end = min(len(x), int(0.012 * SR))
        x[-end:] *= np.linspace(1.0, 0.0, end)[:, None]
        if spec["decay"] and tight > 0.5:
            t = np.arange(len(x)) / SR
            x = x * np.exp(-t / (0.6 - 0.9 * (tight - 0.5)))[:, None]
        role_db = 0.0
        if spec["role"] in ("air", "tail", "debris", "sparkle"):
            role_db += 6 * dist
        elif spec["role"] in ("crack", "click", "mech", "ring"):
            role_db -= 6 * dist
        gain_db = spec["gainDb"] + float(rng.uniform(-1.5, 1.5)) * (0 if not placed else 1) + role_db + float(ov.get("gainDb", 0.0))
        offset = spec["offsetMs"] + (float(rng.uniform(-3, 3)) if placed else 0.0) + float(ov.get("offsetMs", 0.0))
        placed.append({"role": spec["role"], "x": x * 10 ** (gain_db / 20), "align": _onset(x, spec["align"]),
                       "offsetMs": offset, "gainDb": round(gain_db, 2), "pitchSt": round(st, 2), "entry": entry})
    if not placed:
        raise SourceUnavailable("no_sources", sound_class)
    # Align every layer's transient (or peak, for swells) to the anchor's, then shift by its offset.
    anchor = placed[0]["align"]
    starts = [anchor - pl["align"] + int(pl["offsetMs"] * 0.001 * SR) for pl in placed]
    base = min(starts)
    starts = [s - base for s in starts]
    n = max(s + len(pl["x"]) for s, pl in zip(starts, placed))
    loop = is_loop(sound_class)
    if loop and duration_sec:
        n = max(n, int(duration_sec * SR * 1.2))
    mix = np.zeros((n, 2))
    for s, pl in zip(starts, placed):
        seg = pl["x"]
        if loop and len(seg) < n - s:
            seg = sfx_master.loop_crossfade(seg, SR, (n - s) / SR, 0.25)
        mix[s:s + len(seg)] += seg[: n - s]
    if rec.get("comp"):
        mix = compress(mix)
    mix = transient_shape(mix, (tight - 0.5) * 8 - 4 * dist)
    mix = tilt(mix, p["brightness"] / 100 * 6)
    if dist > 0.01:
        # Air absorption: the further away, the lower the cutoff (20 kHz down to 3.5 kHz).
        mix = _filter(mix, None, 20000 * (3500 / 20000) ** dist)
        irs = lib.find(all_tags=("ir",))
        if irs and dist > 0.3:
            ir, ir_sr = lib.load(irs[int(rng.integers(len(irs)))])
            ir = _stereo(sfx_master.resample(sfx_quality.as_frames(ir), ir_sr, SR))
            wet = signal.fftconvolve(mix, ir / (np.abs(ir).sum(axis=0) + 1e-9), axes=0)[: len(mix) + len(ir)]
            mix = np.vstack([mix, np.zeros((len(wet) - len(mix), 2))]) * (1 - dist * 0.5) + wet * dist * 0.5
    out, report = sfx_master.master(mix, SR, sound_class, loop_len_s=duration_sec if loop else None)
    gate = sfx_quality.check(out, SR, sound_class, measured=report["after"], loop_report=report.get("loop"))
    bars = 64
    layer_info = []
    for s, pl in zip(starts, placed):
        env = np.zeros(n)
        seg = np.abs(pl["x"]).max(axis=1)
        env[s:s + len(seg)] = seg[: n - s]
        chunks = np.array_split(env, bars)
        peaks = np.array([c.max() if len(c) else 0.0 for c in chunks])
        layer_info.append({"role": pl["role"], "sourceId": pl["entry"]["id"], "source": pl["entry"]["file"],
                           "pitchSt": pl["pitchSt"], "gainDb": pl["gainDb"], "offsetMs": round(pl["offsetMs"], 1),
                           "startMs": round(s / SR * 1000, 1), "peaks": peaks})
    top = max((li["peaks"].max() for li in layer_info), default=1.0) or 1.0
    for li in layer_info:
        li["waveform"] = [round(float(v / top), 3) for v in li.pop("peaks")]
    return {"audio": out, "sampleRate": SR, "soundClass": sound_class, "material": material, "weight": eff_weight,
            "params": p, "seed": int(seed), "variation": variation, "layers": layer_info, "master": report,
            "gate": gate, "warnings": warnings, "reverb": "ir" if lib.find(all_tags=("ir",)) and dist > 0.3 else "off"}


def render_set(sound_class: str, count: int = 4, *, retries: int = 2, **kwargs: Any) -> list[dict[str, Any]]:
    """A round-robin set: one seed, `count` variations; a take that fails the gate is re-rolled up to
    `retries` times and the best attempt kept (fewest failures)."""
    takes = []
    for i in range(count):
        best = None
        for attempt in range(retries + 1):
            take = render(sound_class, variation=i + attempt * count, **kwargs)
            if best is None or len(take["gate"]["failures"]) < len(best["gate"]["failures"]):
                best = take
            if take["gate"]["pass"]:
                break
        takes.append(best)
    return takes
