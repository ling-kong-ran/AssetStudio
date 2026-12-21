"""Measure which operations actually contribute to the assembled screen image."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ...component_assembly import placement_rotation
from ...solid_bake import CORNERS, _Scene


def support_operations(recipes, components, meshes, interfaces, check):
    """Identify the actual operations holding two required surfaces together.

    A small pin may be completely hidden in every view. Track the closest
    triangles of each measured seat in the source mesh before the distant
    levels choose decorative pieces to drop. Do not protect every touching
    surface on large interlocking modules.
    """
    from ...mesh_clearance import _bvh

    protected = defaultdict(set)
    rows = [
        row
        for row in (interfaces or {}).get("interfaceChecks", ())
        if row.get("ok") and row.get("contactRequired") and row.get("toleranceM")
    ]
    if not rows:
        return protected
    import fcl

    poses = {p["id"]: (cid, p) for cid in meshes for p in components[cid]["placements"]}
    bodies = {}

    def body(name):
        if name not in bodies:
            cid, pose = poses[name]
            parts = meshes[cid]
            offsets = np.cumsum([0] + [len(s.points) for s in parts])
            scale = np.asarray(pose["sizeYUp"], float) / recipes[cid]["size"]
            if pose.get("mirrorX"):
                scale[0] *= -1
            points = np.vstack([s.points for s in parts]) * scale @ placement_rotation(pose).T + pose["centerYUp"]
            triangles = np.vstack(
                [s.faces[:, CORNERS].reshape(-1, 3) + int(i) for s, i in zip(parts, offsets[:-1], strict=True)]
            )
            mesh = _bvh(points, triangles)
            sources = np.repeat([s.source for s in parts], [2 * len(s.faces) for s in parts])
            bodies[name] = (mesh, fcl.CollisionObject(mesh), sources)
        return bodies[name]

    for row in rows:
        check()
        a, b = row["nodes"]
        if a not in poses or b not in poses:
            continue
        _, left, li = body(a)
        _, right, ri = body(b)
        result = fcl.DistanceResult()
        distance = fcl.distance(left, right, fcl.DistanceRequest(enable_nearest_points=True), result)
        if not 0 <= distance <= float(row["toleranceM"]):
            continue
        if 0 <= result.b1 < len(li) and 0 <= result.b2 < len(ri):
            protected[poses[a][0]].add(int(li[result.b1]))
            protected[poses[b][0]].add(int(ri[result.b2]))
    return protected


def measure(recipes, components, meshes, check, *, side=256):
    """Estimate visible area and silhouette support per physical copy.

    Probe all sides, including the underside and oblique angles. A tap on the
    outline carries a higher cost than an interior tap. Hidden geometry has
    non-zero fallback weight in the allocator, so finite sampling cannot
    remove a whole prototype, material or bearing.
    """
    keys = {}
    triangles = []
    indices = []
    for cid, parts in meshes.items():
        check()
        blocks = []
        ids = []
        for shell in parts:
            local = shell.points[shell.faces[:, CORNERS]].reshape(-1, 3, 3)
            blocks.append(local)
            key = keys.setdefault((cid, shell.source), len(keys))
            ids.append(np.full(len(local), key, np.int32))
        base = np.concatenate(blocks) / np.asarray(recipes[cid]["size"])
        ids = np.concatenate(ids)
        for pose in components[cid]["placements"]:
            scale = np.asarray(pose["sizeYUp"], float).copy()
            if pose.get("mirrorX"):
                scale[0] *= -1
            rotation = placement_rotation(pose)
            points = (base * scale) @ rotation.T + pose["centerYUp"]
            triangles.append(points.astype(np.float32))
            indices.append(ids)
    tri = np.concatenate(triangles)
    ids = np.concatenate(indices)
    xyz = tri.reshape(-1, 3)
    lo = xyz.min(0)
    extent = xyz.max(0) - lo
    origin = lo + extent * 0.5
    pitch = np.linalg.norm(extent) / side
    bvh = _Scene(tri)
    directions = np.concatenate([np.eye(3), -np.eye(3), np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1])
    screen = np.indices((side, side)).reshape(2, -1).T - (side - 1) * 0.5
    areas = []
    for n in directions:
        check()
        n = n / np.linalg.norm(n)
        horizontal = np.cross(n, [0, 1, 0] if abs(n[1]) < 0.99 else [1, 0, 0])
        horizontal /= np.linalg.norm(horizontal)
        plane = np.column_stack([horizontal, np.cross(n, horizontal)])
        points = screen @ (plane.T * pitch) + origin + n * (side * pitch)
        hit = bvh.hit(points, np.broadcast_to(-n, points.shape))["primID"]
        mask = (hit >= 0).reshape(side, side)
        border = np.logical_or.reduce([~np.roll(mask, d, axis=a) for a in (0, 1) for d in (-1, 1)])
        row = np.bincount(ids[hit[hit >= 0]], weights=(1.0 + border[mask] * 4.0), minlength=len(keys))
        areas.append(row)
    samples = np.array(areas) * pitch**2
    exposure = 0.6 * samples.max(0) + 0.4 * samples.mean(0)
    out = defaultdict(dict)
    for (cid, k), i in keys.items():
        out[cid][k] = float(exposure[i] / len(components[cid]["placements"]))
    return out
