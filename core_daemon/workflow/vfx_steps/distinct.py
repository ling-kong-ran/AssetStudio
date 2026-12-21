"""Group related baked motions by comparing viewport samples on disk."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence


@dataclass(frozen=True)
class Motion:
    field: np.ndarray
    silhouette: np.ndarray
    velocity: np.ndarray
    envelope: np.ndarray


def _unit(v):
    return v / max(1e-7, float(np.sqrt(np.sum(v*v))))


def measure(images):
    """Compare movement on a constant neutral stage, never the art name, seed or hue.
    Trim inactive time, register the whole clip once (never recentre individual frames),
    and pool a small amount of spatio-temporal jitter around the strongest events.
    """
    energy = []
    for frame in images:
        rgb = np.asarray(frame.convert("RGB").resize((48, 48), Image.Resampling.BOX), np.float32)
        delta = np.abs(rgb - [17, 21, 28]).max(axis=2)
        energy.append(np.sqrt(np.maximum(0, delta - 9)))
    if len(energy) < 3:
        return None
    clip = np.asarray(energy, np.float32)
    intensity = clip.sum(axis=(1, 2))
    if float(intensity.max()) < 1.0:
        return None
    visible = np.flatnonzero(intensity >= .038*intensity.max())
    clip = clip[visible[0]:visible[-1]+1]
    if len(clip) < 3:
        return None
    area = clip.sum(axis=0)

    def span(axis):
        dist = np.cumsum(area.sum(axis=axis))
        return np.searchsorted(dist, [.012*dist[-1], .988*dist[-1]])

    left, right = span(0)
    top, bottom = span(1)
    size = int(max(bottom-top+1, right-left+1, 8))
    # The square respects aspect ratio and can extend beyond the stage.
    grid = (np.arange(36)+.5)*(size/36)-size*.5
    x = np.clip(np.rint(grid + (left+right)*.5).astype(int), 0, 47)
    y = np.clip(np.rint(grid + (top+bottom)*.5).astype(int), 0, 47)
    grid = clip[:, y[:, None], x].reshape(len(clip), 12, 3, 12, 3).mean(axis=(2,4))
    time = np.linspace(0, 8, len(grid))
    weight = np.maximum(0, 1.25 - np.abs(time[None, :] - np.arange(9)[:, None]))
    if len(clip) < 5:
        weight = 1.0 / (.15 + (time[None, :] - np.arange(9)[:, None])**2)
    bins = (weight / weight.sum(axis=1, keepdims=True)).astype(np.float32)
    signal = (bins @ grid.reshape(len(clip), -1)).reshape(9,12,12)
    return _features(signal)


def _features(signal):
    return Motion(_unit(signal), _unit(signal.max(axis=0)), _unit(np.diff(signal, axis=0)),
                  _unit(signal.sum(axis=(1,2))))


@lru_cache(maxsize=320)
def _read(path: Path, modified: int, size: int):
    if size > 32_000_000:
        return None
    try:
        with Image.open(path) as im:
            if im.size != (360,360) or im.format != "WEBP" or getattr(im,"n_frames",1) > 240:
                return None
            return measure(ImageSequence.Iterator(im))
    except (ValueError, OSError, EOFError):
        return None


def captured(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return _read(path, stat.st_mtime_ns, stat.st_size)


def compare(a: Motion, b: Motion):
    def aligned(mirror):
        scores = [float(np.sum(u * (v[..., ::-1] if mirror else v))) for u,v in (
            (a.field,b.field), (a.silhouette,b.silhouette), (a.velocity,b.velocity))]
        envelope = float(np.sum(a.envelope*b.envelope))
        field, shape, change = scores
        score = .47*field+.19*shape+.23*max(0.,change)+.11*envelope
        return (min(1., score), field, shape, change, envelope)
    return max(aligned(False), aligned(True))


def mechanism(graph: dict) -> str:
    """Use the principal spatial operators. Extra sparks and smoke are not new mechanics."""
    parts = [layer["medium"] for layer in graph.get("layers", [])
             if layer.get("visible", True) and layer.get("medium")]
    forms = [m["mode"] for m in parts if m["mode"] not in {
        "draw", "vapor", "spark", "light", "stone", "spall", "scatter", "print"}]
    shape = sorted(set(forms or (m["mode"] for m in parts)))
    return ("loop/" if (graph.get("design") or {}).get("loop") else "hit/") + "+".join(shape)


def match(a: Motion, a_key: str, b: Motion, b_key: str) -> dict:
    affinity, layout, outline, change, rhythm = compare(a,b)
    related = a_key == b_key and a_key not in {"hit/", "loop/", ""}
    # A new motion must survive a mirror, a proportional retime, and replacement of its pigment.
    # Avoid merging dissimilar kinetics solely because both climax in the centre of the frame.
    twin = (affinity >= .91 and layout >= .9 and outline >= .86 and change >= .73)
    variation = (related and affinity >= .75 and layout >= .76 and outline >= .83
                 and rhythm >= .92 and change >= .36)
    return {"similar": twin or variation, "sameAction": related,
            "affinity": round(affinity, 4), "layout": round(layout, 4), "outline": round(outline, 4),
            "change": round(change, 4), "rhythm": round(rhythm, 4)}
