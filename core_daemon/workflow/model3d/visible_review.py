"""Localize review findings on the actual, first-hit surfaces of a registered assembly.

The observations guide the next edit. They neither score the asset nor supply
texture pixels. An ambiguous camera or a mismatched render gives no evidence.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ...store import Problem
from . import blockout, outline_review, reference_fit as rf

logger = logging.getLogger(__name__)


def _frame(image, size):
    """Undo the border of a square concept camera preview, without fitting to its alpha."""
    with Image.open(image) as im:
        if im.mode != "RGBA" or im.width != im.height or not 64 <= im.width <= 4096:
            return None
        pixels = np.asarray(im)
    w, h = size
    scale = len(pixels) / (max(w, h) * blockout.CONCEPT_SENSOR_MARGIN)
    y, x = np.indices((h, w), dtype=np.float32)
    x = (x + .5 - w / 2) * scale + (len(pixels) - 1) / 2
    y = (y + .5 - h / 2) * scale + (len(pixels) - 1) / 2
    return cv2.remap(pixels, x, y, cv2.INTER_LINEAR)


def _summary(rgb):
    """Median colour and lit range tolerate isolated specular pixels."""
    luma = rgb @ np.array([.2126, .7152, .0722])
    return {"rgb": np.rint(np.median(rgb, axis=0)).astype(int).tolist(),
            "range": np.rint(np.percentile(luma, [10, 90])).astype(int).tolist()}


def _finishes(geo, palette):
    mapping = {}
    for i, material in enumerate(geo.materials or ()):
        params = material.get("extras", {}).get("studioTile", {}).get("parameters")
        names = [name for name, values in palette.items() if values == params]
        if len(names) == 1:
            mapping[i] = names[0]
    return mapping


def observe(geo, ids, ref, frame, owners, palette):
    """Use opaque samples for colour and all projected instances for area.

    An adjacent silhouette deficit is an observation, not proof that the
    nearest member should expand. Never attribute a distant hole to a part.
    """
    if frame is None or frame.shape != (*ids.shape, 4) or ref.mask.shape != ids.shape:
        return {}
    if not geo.owners or any(node not in owners for node in geo.owners):
        return {}
    hit = ids >= 0
    alpha = frame[..., 3] >= 128
    registered = np.count_nonzero(hit & alpha) / max(1, np.count_nonzero(hit | alpha))
    overlap = np.count_nonzero(hit & ref.mask) / max(1, np.count_nonzero(hit | ref.mask))
    if registered < .95 or overlap < .70 or hit.sum() < 256:
        return {}
    names = list(dict.fromkeys(owners[name] for name in geo.owners))
    index = np.array([names.index(owners[name]) for name in geo.owners])
    labels = np.full(ids.shape, -1, np.int32)
    labels[hit] = index[geo.nodes[ids[hit]]]
    count = len(names)
    seen = np.bincount(labels[hit], minlength=count)
    # Only assign the closest strip of missing contour to a neighbour. Do
    # not rank broad unseen areas as a defect in a tiny bordering object.
    distance, nearest = distance_transform_edt(~hit, return_indices=True)
    near = ~hit & ref.mask & (distance <= .035 * max(hit.shape))
    adjacent = np.bincount(labels[tuple(nearest[:, near])], minlength=count)
    excess = np.bincount(labels[hit & ~ref.mask], minlength=count)
    inside = (frame[..., 3] >= 246) & hit & ref.mask
    expected, actual = ref.rgb[inside], frame[inside, :3]
    part_ids = labels[inside]
    slots = geo.slots[ids[inside]]
    finish = _finishes(geo, palette)
    result = {}
    for i, name in enumerate(names):
        n = int(seen[i])
        row = result[name] = {
            "visiblePx": n, "share": round(float(n / seen.sum()), 5),
            "outsidePx": int(excess[i]), "adjacentGapPx": int(adjacent[i]),
        }
        sel = np.flatnonzero(part_ids == i)
        if len(sel) < max(48, .45 * n):
            continue
        row.update(reference=_summary(expected[sel]), lit=_summary(actual[sel]))
        keys, counts = np.unique(slots[sel], return_counts=True)
        major = int(keys[counts.argmax()])
        if major in finish and counts.max() > len(sel) * .4:
            row["finish"] = finish[major]
    return {"registration": round(float(registered), 4), "overlap": round(float(overlap), 4),
            "resolution": list(ref.size), "members": result}


def measure(state, image):
    assembly = state.get("assembly") or {}
    camera = state.get("camera") or {}
    if (not assembly.get("owners") or not assembly.get("procedural")
            or not assembly.get("triangles")
            or camera.get("ambiguous") or camera.get("roll") or not blockout.concept_projection(camera)):
        return {}
    try:
        ref = rf.Reference.load(outline_review.measured_reference(state), 384)
        w, h = camera["image"]["aspect"]
        if abs(h / w - ref.aspect) > max(.012, 1.5 / w):
            return {}
        frame = _frame(image, ref.size)
        if frame is None:
            return {}
        geo = rf.Triangles.load(Path(assembly["glbPath"]))
        ids, _ = geo.trace(np.asarray(camera["target"]), rf.camera_values(camera), ref.size)
        return observe(geo, ids, ref, frame, assembly["owners"], (state.get("modulePlan") or {}).get("palette") or {})
    except (ImportError, ArithmeticError, ValueError, TypeError, KeyError, IndexError, OSError, Problem, cv2.error) as exc:
        reason = str(exc)
        logger.warning("Local review unavailable: %s", reason)
        from .. import gates
        try:
            gates.context().log(f"visible_review: local review unavailable ({reason})")
        except RuntimeError:
            pass
        return {"unavailable": True, "reason": reason}


def focus(row):
    """Prioritize visible area and verified differences. Leave severity to the reviewer."""
    n = row["visiblePx"]
    mismatched = min(n, row["outsidePx"] + .5 * row["adjacentGapPx"])
    chroma = contrast = 0.
    if "lit" in row:
        def signals(item):
            rgb = np.asarray(item["rgb"])
            lo, hi = item["range"]
            return rgb - rgb.mean(), hi - lo

        a, x = signals(row["lit"])
        b, y = signals(row["reference"])
        chroma = min(1., float(np.linalg.norm(a - b)) / 45.)
        contrast = min(1., abs(x - y) / 65.)
    return (n + 2 * mismatched) * (1 + .55 * chroma + .30 * contrast)


def finish_note(row):
    """The same measured appearance, whether reporting a whole or an individual repaint."""
    if not row or "lit" not in row:
        return ""
    a, b = row["lit"], row["reference"]
    text = (f"median lit RGB {a['rgb']} vs reference {b['rgb']}, luminance p10-90 "
            f"{a['range']} vs {b['range']}")
    return text + (f", most visible finish {row['finish']}" if row.get("finish") else "")


def note(row):
    if not row or row["visiblePx"] < 48:
        return ""
    n = row["visiblePx"]
    notes = []
    if row["outsidePx"] > .06 * n:
        notes.append(f"{row['outsidePx'] / n:.0%} outside reference contour")
    if row["adjacentGapPx"] > .06 * n:
        notes.append("a nearby silhouette gap, verify which neighbour owns it")
    if surface := finish_note(row):
        notes.append(surface)
    return ("Visible copies together: " + ", ".join(notes)) if notes else ""


def observations(evidence):
    """Share registered local measurements without leaking grading or other reviewers' verdicts."""
    members = (evidence.get("local") or {}).get("members") or {}
    rows = [f"{cid}: {text}" for cid, row in members.items() if (text := note(row))]
    if not rows:
        return ""
    return ("\nRegistered samples at the concept camera. Colour statistics pool visible opaque pixels inside "
            "both silhouettes, with the model lit as in conceptCamera.png. Lighting and occlusion affect them. "
            "They are neither material parameters nor target values. Gaps may belong to neighbouring parts.\n"
            + "\n".join(rows) + "\n")
