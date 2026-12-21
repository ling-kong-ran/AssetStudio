"""Estimate a studio key from within-material shading in a single concept.

The result only affects a second inspection render. It never enters a texture,
the archived model, the calibrated neutral comparison or its score.
"""

from __future__ import annotations

import itertools
import json

import numpy as np

from . import reference_fit as rf


def _groups(normals, values, labels):
    # Compress thousands of rays on one large panel to one observation.
    # Compare distinct orientations of the same material so different
    # albedos cannot masquerade as a gradient in illumination.
    bins = np.rint(normals * 4).astype(int) + 4
    key = (bins @ [1, 9, 81]) + labels * 729
    order = key.argsort(kind="stable")
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(key[order])), len(key)]
    out = {}
    for start, end in itertools.pairwise(cuts):
        if end - start < 20:
            continue
        ids = order[start:end]
        n = normals[ids].mean(axis=0)
        out.setdefault(labels[ids[0]], []).append(
            (n / np.linalg.norm(n), np.median(values[ids]), np.sqrt(min(end - start, 1000)))
        )
    return out


def fit(normals, rgb, labels):
    """Choose a broad light with evidence from independent finishes."""
    if len(rgb) < 512:
        return None
    luma = rgb @ np.array([0.213, 0.715, 0.072])
    keep = (luma > 12) & (rgb.max(axis=1) < 248)
    if keep.sum() < 512:
        return None
    groups = _groups(normals[keep], np.log(luma[keep]), labels[keep])
    az, el = np.radians(np.meshgrid(np.arange(0, 360, 15), [12, 25, 40, 55, 70, 85])).reshape(2, -1)
    keys = np.stack((np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)), axis=1)
    scores, gains = [], []
    for entries in groups.values():
        if len(entries) < 3:
            continue
        directions, y, weights = (np.asarray(x) for x in zip(*entries))
        if np.min(directions @ directions.T) > 0.55:
            continue
        weights /= weights.sum()
        y -= weights @ y
        if np.sqrt(weights @ (y**2)) < 0.07:
            continue
        # A soft area source over a diffuse environment. Fit the contrast
        # independently for each finish. Reflections are bounded outliers.
        y = np.clip(y, -0.52, 0.52)
        x = np.maximum(0, directions @ keys.T)
        x -= weights @ x
        gain = np.clip((weights * y) @ x / (weights @ (x*x) + 0.012), 0, 0.8)
        error = np.abs(y[:, None] - x * gain)
        scores.append(1 - (weights @ error) / max(1e-6, weights @ np.abs(y)))
        gains.append(gain)
    if len(scores) < 2:
        return None
    # A single shiny material cannot select its own specular highlight as
    # the key. Leave each finish out once and check the held-out prediction.
    scores = np.array(scores)
    total = scores.sum(axis=0)
    tests = np.array([s[np.argmax(total - s)] for s in scores])
    if np.median(tests) < 0.1 or (tests > 0).sum() < max(2, len(tests) * 0.6):
        return None
    best = np.argmax(total)
    gain = float(np.median(np.asarray(gains)[:, best]))
    if gain < 0.1:
        return None
    return {"directionYUp": keys[best].round(6).tolist(), "contrast": round(gain, 4),
            "support": len(tests), "heldOut": round(float(np.median(tests)), 4)}


def estimate(inspector, path, camera):
    if not camera.get("image") or not camera.get("target") or camera.get("ambiguous") or camera.get("roll"):
        return None
    ref = rf.Reference.load(path, 320)
    origin, rays = rf._rays(np.asarray(camera["target"]), rf.camera_values(camera), ref.size)
    pixels = np.flatnonzero(ref.mask)
    if len(pixels) > 100_000:
        pixels = pixels[::(len(pixels) + 99_999) // 100_000]
    rays = rays[pixels]
    hit = inspector._tree.hit(np.broadcast_to(origin - inspector.anchor, rays.shape), rays)
    valid = np.flatnonzero(hit["primID"] >= 0)
    if len(valid) < 512:
        return None
    primitive = np.searchsorted(inspector.offsets, hit["primID"][valid], side="right") - 1
    normals = hit["Ng"][valid]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-16)
    # Exclude glancing edges, cut-outs, unlit, emissive and transmissive
    # materials, as well as metallic mirror-like surfaces.
    groups = {}
    slots = []
    for key, mat in inspector.materials:
        ext = mat.get("extensions", {})
        pbr = mat.get("pbrMetallicRoughness", {})
        if (key is None or mat.get("alphaMode", "OPAQUE") != "OPAQUE"
                or "KHR_materials_transmission" in ext or "KHR_materials_unlit" in ext
                or any(mat.get("emissiveFactor", []))
                or (pbr.get("metallicFactor", 1) > 0.7 and pbr.get("roughnessFactor", 1) < 0.4)):
            slots.append(-1)
        else:
            params = mat.get("extras", {}).get("studioTile", {}).get("parameters")
            identity = json.dumps(params, sort_keys=True) if isinstance(params, list) else key
            slots.append(groups.setdefault(identity, len(groups)))
    labels = np.asarray(slots)[primitive]
    use = (labels >= 0) & ((normals * rays[valid]).sum(axis=1) < -0.18)
    return fit(normals[use], ref.rgb.reshape(-1, 3)[pixels[valid[use]]], labels[use])
