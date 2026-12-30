"""Repair silhouette lost when whole operations were assigned to the detail bake."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from ... import component_assembly, stage_quality
from ...solid_bake import CORNERS
from . import module_lods as lods


def pair_cuts(shell):
    """Undo redundant CSG fan centres inside two coplanar triangles.

    Every triangle initially uses three quads. Across a shared diagonal,
    its midpoint can serve as the centre of a four-quad patch instead. All
    boundary edges, their UVs and their original split vertices survive.
    """
    if shell.facets or shell.smooth or shell.bands or not lods._compact(shell).facets:
        return shell

    # Each edge from a corner to its adjacent midpoint has a twin that
    # starts at the other corner. No geometric proximity matching.
    f = shell.faces
    order = np.argsort(f[:, 1], kind="stable")
    if len(order) % 2:
        return shell
    i, j = order[::2], order[1::2]
    step = 1 if f[0, 1] == f[1, 3] else -1
    nxt = np.roll(np.arange(len(f)).reshape(-1, 3), -step, axis=1).ravel()
    if not (np.all(f[i, 1] == f[j, 1]) and np.all(f[nxt[i], 0] == f[j, 0]) and np.all(f[nxt[j], 0] == f[i, 0])):
        return shell
    uv = shell.charts
    names = np.asarray(shell.finishes)
    # A texture island or winding change forbids joining the two triangles.
    same = names[i] == names[j]
    for left, right in ((i, j), (j, i)):
        same &= np.all(uv[left, 0] == uv[nxt[right], 0], axis=1)
    same &= np.all(uv[i, 1] == uv[j, 1], axis=1)
    # Reject charts that warp within a triangle. Replacing their fan
    # centre would otherwise change the interpolation of a texture.
    patches = uv.reshape(-1, 3, 4, 2)
    vertices = patches[:, :, 0]
    mid = (uv[:, 0] + uv[nxt, 0]) / 2
    tol = np.ptp(shell.points, axis=0).max() * 1e-6
    affine = np.max(abs(vertices.mean(1, keepdims=True) - patches[:, :, 2]), axis=(1, 2)) < tol
    affine &= np.max(abs(mid - uv[:, 1]).reshape(-1, 6), axis=1) < tol
    affine &= np.all((uv[:, 1] == uv[nxt, 3]).reshape(-1, 6), axis=1)
    same &= affine[i // 3] & affine[j // 3]
    i, j = i[same], j[same]
    if not len(i):
        return shell
    c, d = nxt[nxt[i]], nxt[nxt[j]]
    # The two original triangles must form a strictly convex planar quad.
    corners = np.column_stack((i, d, j, c))
    p = shell.points[f[corners, 0]]
    edges = np.roll(p, -1, axis=1) - p
    normals = np.cross(edges, np.roll(edges, -1, axis=1))
    areas = np.linalg.norm(normals, axis=2)
    normals /= np.maximum(areas[:, :, None], 1e-30)
    same_plane = np.max(abs(normals - normals[:, :1]), axis=(1, 2)) < 1e-6
    ct = uv[corners, 0]
    edge_uv = np.roll(ct, -1, axis=1) - ct
    following = np.roll(edge_uv, -1, axis=1)
    winding = edge_uv[:, :, 0] * following[:, :, 1] - edge_uv[:, :, 1] * following[:, :, 0]
    valid = same_plane & (areas.min(1) > 0) & (np.min(winding, axis=1) * np.max(winding, axis=1) > 0)
    if not valid.any():
        return shell
    used = np.zeros(len(f) // 3, bool)
    chosen = []
    for k in np.argsort(-areas.min(1), kind="stable"):
        a, b = i[k] // 3, j[k] // 3
        if valid[k] and not used[a] and not used[b]:
            chosen.append(k)
            used[a] = used[b] = True
    # Outgoing boundary half-edges, in order around each patch.
    boundary = np.column_stack((nxt[j], d, nxt[i], c))[chosen]
    centre = i[chosen, None]
    prev = np.roll(boundary, 1, axis=1)
    keep = np.repeat(~used, 3)

    def patch(values):
        mids = values[boundary, 1]
        central = np.broadcast_to(values[centre, 1], mids.shape)
        return np.stack([values[boundary, 0], mids, central, values[prev, 1]], axis=2)

    faces, charts = patch(f), patch(uv)
    faces = np.concatenate([f[keep], faces.reshape(-1, 4)])
    charts = np.concatenate([uv[keep], charts.reshape(-1, 4, 2)])
    names = np.concatenate([names[keep], names[boundary].ravel()])
    points, inverse = np.unique(faces.ravel(), return_inverse=True)
    return replace(
        shell, points=shell.points[points], faces=inverse.reshape(-1, 4),
        charts=charts, finishes=tuple(names.tolist()),
    )


def _mask(group, size, poses, side, anchors):
    """Use the delivery cameras and the same physical frame as retain_frame."""
    local = np.concatenate([s.points[s.faces[:, CORNERS]].reshape(-1, 3, 3) for s in group]) / size
    copies = []
    for pose in poses:
        scale = np.array(pose["sizeYUp"], float)
        if pose.get("mirrorX"):
            scale[0] *= -1
        copies.append((local * scale) @ component_assembly.placement_rotation(pose).T + pose["centerYUp"])
    masks, _ = stage_quality._rasterize_silhouette_views(np.concatenate(copies), side, anchors)
    return np.stack([masks[k] for k in anchors])


def _restore(options, remaining, reference, current, threshold, check):
    """Spend triangles where they recover actual missing pixels across views.

    Each candidate stores only its initially uncovered pixels. Recompute gain
    against the latest union so two overlapping solids never earn credit for
    the same missing pixel. A change may also introduce unwanted pixels.
    """
    selected = defaultdict(list)
    area = np.maximum(1, reference.sum((1, 2)))
    while options and remaining > 0:
        check()
        overlap = (reference & current).sum((1, 2))
        union = np.maximum(1, (reference | current).sum((1, 2)))
        weight = (1 + np.maximum(0, threshold - 100 * overlap / union)) / area
        best = None
        gain = 0
        for key, (delta, pixels) in options.items():
            if delta > remaining:
                continue
            benefit = sum(
                w * (np.count_nonzero(~current[i].flat[good]) - np.count_nonzero(~current[i].flat[bad]))
                for i, (w, (good, bad)) in enumerate(zip(weight, pixels, strict=True))
            )
            if benefit > gain * delta:
                best, gain = key, benefit / delta
        if best is None:
            break
        delta, pixels = options.pop(best)
        for i, (good, bad) in enumerate(pixels):
            current[i].flat[good] = True
            current[i].flat[bad] = True
        remaining -= delta
        selected[best[0]].append(best[1])
    return selected


def repair(recipes, meshes, components, maximum, masks, low, anchors, minimum, check):
    """Return replacement recipes only for prototypes losing projected area.

    The masks guide allocation, never acceptance. Callers recompile the
    selected operations and inspect the actual assembled GLB independently.
    """
    reference = np.stack([masks[k] for k in anchors])
    current = np.stack([low[k] for k in anchors])
    side = reference.shape[1]
    remaining = maximum
    options = {}
    candidates = {}
    for cid, recipe in recipes.items():
        check()
        poses = components[cid]["placements"]
        original = meshes[cid]
        count = lods._count(original) * len(poses)
        remaining -= count
        skipped = recipe.get("bakeOnly")
        if not skipped or recipe.get("constructionVersion", 1) < 2:
            continue
        full = lods._groups(recipe, 0)
        complete = [s for shells in full.values() for s in shells]
        before = _mask(complete, recipe["size"], poses, side, anchors)
        after = _mask(original, recipe["size"], poses, side, anchors)
        # Keep intact prototypes byte-identical. Empty projections may be
        # subpixel in this camera and do not identify a missing operation.
        if not np.any(before & reference & ~current):
            continue
        if np.all(100 * (before & after).sum((1, 2)) >= minimum * (before | after).sum((1, 2))):
            continue
        compressed = [pair_cuts(sh) for sh in original]
        savings = count - lods._count(compressed) * len(poses)
        remaining += savings
        candidates[cid] = savings
        coarse = lods._groups(recipe, 4)
        for key in skipped:
            check()
            group = coarse.get(key)
            if not group or key not in full or not lods._same_finishes(full[key], group):
                continue
            triangles = lods._count([pair_cuts(sh) for sh in group]) * len(poses)
            if triangles > maximum:
                continue
            new = _mask(group, recipe["size"], poses, side, anchors) & ~current
            if np.any(new & reference):
                indices = [
                    (np.flatnonzero(m & r), np.flatnonzero(m & ~r))
                    for m, r in zip(new, reference, strict=True)
                ]
                options[cid, key] = triangles, indices
    selected = _restore(options, remaining, reference, current, minimum, check)
    if not selected:
        return None
    updated = dict(recipes)
    variants = dict(meshes)
    changes = {}
    for cid, savings in candidates.items():
        check()
        restore = sorted(selected.get(cid, ()))
        if not restore and not savings:
            continue
        rec = recipes[cid]
        resolutions = {**rec["resolutions"], **{str(k): 4 for k in restore}}
        updated[cid] = {
            **rec, "pairedCuts": True, "resolutions": resolutions,
            "bakeOnly": sorted(set(rec["bakeOnly"]) - set(restore)),
        }
        variants[cid] = lods.detail_shells(updated[cid])
        changes[cid] = {"restored": restore, "savedTriangles": savings}
    return updated, variants, changes
