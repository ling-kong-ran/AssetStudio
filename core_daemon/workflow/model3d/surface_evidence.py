"""Locate visible accents in part-local coordinates, without projecting colour onto the model."""

from __future__ import annotations

import cv2
import numpy as np

from ...assembly_constraints import frame
from . import box_visibility


def _hits(shot, placements):
    (w, h), labels, near, _, origin, rays = shot
    local = np.zeros((w * h, 3), np.float32)
    faces = np.full(w * h, -1, np.int8)
    for i, p in enumerate(placements):
        box = p.get("imageBox")
        if not box:
            continue
        centre, basis, half = frame(p)
        px = np.flatnonzero(labels == i)
        if len(px) < 96:
            continue
        y, x = np.divmod(px, w)
        x0, y0, x1, y1 = box
        px = px[(x >= w*x0) & (x < w*x1) & (y >= h*y0) & (y < h*y1)]
        if len(px) < 96:
            continue
        point = ((origin - centre + rays[px] * near[px, None]) @ basis) / half
        if p.get("mirrorX"):
            point[:, 0] *= -1
        axis = np.argmax(abs(point), axis=1)
        # Reject edge-on slivers, as well as samples near ambiguous corners.
        angle = np.abs((rays[px] * basis.T[axis]).sum(axis=1)) / np.linalg.norm(rays[px], axis=1)
        stable = (angle >= .24) & (np.partition(abs(point), 1, axis=1)[:, 1] < .96)
        face = axis * 2 + (point[np.arange(len(px)), axis] > 0)
        faces[px[stable]] = face[stable]
        local[px] = point * 50
    return labels, faces, local


def _hex(rgb):
    return np.rint(np.median(rgb, axis=0)).astype(np.uint8).tobytes().hex()


def _accents(rgb, pixels, coords, size):
    """Recover coherent, sparse colour changes rather than highlights or isolated pixels."""
    w, _ = size
    values = rgb[pixels].astype(np.float32)
    base = np.median(values, axis=0)
    intensity = values.mean(axis=1)
    chroma = values - intensity[:, None]
    chromatic = np.linalg.norm(chroma - (base - base.mean()), axis=1)
    vivid = np.ptp(values, axis=1) > np.maximum(36., .24 * values.max(axis=1))
    different = (chromatic > max(25., 2.7 * np.median(chromatic))) & (intensity > 45.) & vivid
    if different.sum() < 6 or different.mean() > .45:
        return []
    y, x = np.divmod(pixels, w)
    y, x = y - y.min(), x - x.min()
    mask = np.zeros((y.max()+1, x.max()+1), np.uint8)
    mask[y, x] = different
    _, groups, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for k in np.argsort(-stats[1:, 4], kind="stable")[:16] + 1:
        if stats[k, 4] < max(6, .003 * len(pixels)):
            break
        used = groups[y, x] == k
        xyz = coords[used]
        score = float(np.sqrt(len(xyz)) * np.median(chromatic[used]))
        lo, hi = np.percentile(xyz, [5, 95], axis=0)
        if np.max(hi - lo) < 3 or np.max(hi - lo) > 92:
            continue
        candidates.append((score, [_hex(values[used]), *np.rint((lo + hi) * .5).astype(int).tolist(),
                                   *np.rint(hi - lo).astype(int).tolist()]))
    candidates.sort(key=lambda row: -row[0])
    return [row for _, row in candidates[:4]]


def observe(image, mask, camera, placements, check):
    """Require agreement on the instance, visible face and location across possible cameras."""
    from .blockout import project_boxes

    views = camera.get("candidates") if camera.get("ambiguous") else [camera]
    if not views or len(views) > 4 or (camera.get("ambiguous") and len(views) < 2):
        return {}
    if min(image.size) < 96:
        return {}
    side = min(max(image.size), 640)
    valid = None
    for view in views:
        check()
        if not view.get("image") or not view.get("target"):
            return {}
        shot = box_visibility.trace(view, placements, project_boxes(view, placements), side)
        if shot is None:
            return {}
        ids, side_ids, xyz = _hits(shot, placements)
        if valid is None:
            size = shot[0]
            rgb = np.array(image.convert("RGB").resize(size)).reshape(-1, 3)
            valid = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).ravel().astype(bool)
            labels, faces, local = ids, side_ids, xyz
            valid &= faces >= 0
        else:
            if size != shot[0]:
                return {}
            valid &= (labels == ids) & (faces == side_ids) & (np.max(abs(local - xyz), axis=1) < 9.)
    result = {}
    for i, p in enumerate(placements):
        check()
        px = np.flatnonzero(valid & (labels == i))
        if len(px) < 128:
            continue
        face_sizes = np.bincount(faces[px], minlength=6)
        observations = {}
        for face in np.argsort(-face_sizes, kind="stable")[:3]:
            if face_sizes[face] < max(96, .10 * len(px)):
                break
            sample = px[faces[px] == face]
            color = rgb[sample]
            light = color @ [.21, .72, .07]
            accents = _accents(rgb, sample, local[sample], size)
            key = ("+" if face % 2 else "-") + "XYZ"[face // 2]
            observations[key] = [_hex(color), *np.rint(np.percentile(light, [10, 90])).astype(int).tolist(), *accents]
        if observations:
            result[p["id"]] = observations
    return result
