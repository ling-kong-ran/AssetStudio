"""Remove redundant cross-sections from a distant copy of a swept surface."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ... import solid_model, strip_uv


def _chord(a, b, c):
    """Distance vector from the A–C line to B, and whether its foot is on the segment."""
    axis = c - a
    length2 = (axis * axis).sum(-1)
    along = ((b - a) * axis).sum(-1)
    ratio = np.divide(along, length2, out=np.zeros_like(along), where=length2 > 0)
    return b - a - ratio[..., None] * axis, (along > 0) & (along < length2)


def _candidates(walls, merged):
    a, b, c = walls[:-1, :, 0], walls[:-1, :, 3], walls[1:, :, 3]
    error, between = _chord(a, b, c)
    # Do not cut across an elbow where the new centreline misses the old
    # section, even if all the individual generators still face forward.
    offset, inside = _chord(a.mean(1), b.mean(1), c.mean(1))
    reach = ((b.mean(1, keepdims=True) - b) * offset[:, None]).sum(2).max(1)
    valid = between.all(1) & inside & (reach >= (offset * offset).sum(1) - 1.e-15)

    left, right = solid_model.face_normals(merged)
    valid &= (solid_model.enough_area(left, right) & ((left * right).sum(2) > 0)).all(1)
    old_left, old_right = solid_model.face_normals(walls)
    for old, new in ((old_left, left), (old_right, right)):
        valid &= ((old[:-1] * new).sum(2) > 0).all(1) & ((old[1:] * new).sum(2) > 0).all(1)
    return valid, np.linalg.norm(error, axis=2).max(1)


def simplify(shell):
    """Join disjoint pairs of rows, keeping caps, the closing seam and slot boundaries."""
    if shell.joined or shell.bands or shell.facets:
        return shell
    rows = strip_uv.wall_rows(shell.points, shell.faces, shell.sides)
    if rows is None:
        return shell
    faces, order, closed = rows
    count, n = faces.shape[:2]
    # A welded loop needs at least three distinct rings. An open path
    # needs its two end rings and the one remaining strip between them.
    minimum = 3 if closed else 1
    if count <= minimum:
        return shell
    wall = count * n
    slots = np.asarray(shell.finishes[:wall]).reshape(count, n)
    combined = faces[:-1].copy()
    combined[:, :, 2:] = faces[1:, :, 2:]
    quads = shell.points[combined]
    valid, error = _candidates(shell.points[faces], quads)
    valid &= (slots[1:] == slots[:-1]).all(1)
    if not valid.any():
        return shell
    charts = shell.charts[:wall, order].reshape(count, n, 4, 2)
    merged = strip_uv.joined_rows(charts, quads)
    valid &= strip_uv.valid_rows(quads, merged)
    occupied = np.zeros(count, bool)
    take = []
    for i in np.argsort(error, kind="stable"):
        if len(take) >= count - minimum:
            break
        if valid[i] and not (occupied[i] or occupied[i + 1]):
            take.append(i)
            occupied[i:i + 2] = True
    if not take:
        return shell
    ids = np.arange(wall).reshape(count, n)[take]
    keep = np.ones(len(shell.faces), bool)
    keep[ids + n] = False
    updated, layout = shell.faces.copy(), shell.charts.copy()
    updated[ids] = combined[take][:, :, order]
    layout[ids] = merged[take][:, :, order]
    used, remap = np.unique(updated[keep], return_inverse=True)
    return replace(
        shell, points=shell.points[used], faces=remap.reshape(-1, 4), charts=layout[keep],
        finishes=tuple(name for name, kept in zip(shell.finishes, keep, strict=True) if kept),
    )
