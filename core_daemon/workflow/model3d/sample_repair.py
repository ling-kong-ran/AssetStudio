"""Repair topology caused by discrete sampling before unwrapping the game mesh."""

from __future__ import annotations

import numpy as np

from ... import stage_quality
from . import module_lods as lods


def _faults(shells):
    """Use the delivery weld tolerance, tracking each triangle's construction operation."""
    offsets = np.cumsum([0] + [len(s.points) for s in shells])
    points = np.vstack([s.points for s in shells])
    faces = np.vstack(
        [s.faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3) + int(o) for s, o in zip(shells, offsets[:-1], strict=True)]
    )
    report = stage_quality._analyze_part_topology(points, faces, None)
    mask = np.logical_or.reduce(
        [report[k] for k in ("interiorMask", "inwardMask", "duplicateMask", "degenerateMask")]
    )
    sources = np.repeat(np.arange(len(shells)), [2 * len(s.faces) for s in shells])
    defects = set()
    for k in np.unique(sources[mask]):
        s = shells[k]
        defects.add(s.source)
        defects.update(s.joined)
    return defects, len(report["boundaryEdges"]) + len(report["nonManifoldEdges"])


def _identity(shells):
    return [(s.source, s.joined, frozenset(s.finishes)) for s in shells]


def refine(recipes, meshes, copies, maximum, check):
    """Keep the master and intact prototypes untouched. Never remove an operation.

    A rounded corner can weld to another surface at one tessellation and
    separate at the next. Try nearby resolutions only on the offending
    operations. Retain the old mesh and report failure if no verified
    alternative fits the remaining triangle budget.
    """
    remaining = maximum - sum(lods._count(sh) * copies[k] for k, sh in meshes.items())
    results = {}
    for cid in sorted(meshes):
        check()
        original = recipes[cid]
        shells = meshes[cid]
        if original.get("purpose") != "game" or not shells:
            continue
        bad, edges = _faults(shells)
        if not bad and not edges:
            continue
        record = results[cid] = {"operations": sorted(bad), "repaired": False}
        if not bad or len(bad) > 16:
            continue
        previous = original.get("resolutions") or {}
        seen = set()
        for shift in (-1, 1, -2, 2, -4, 4):
            check()
            levels = {str(k): max(0, min(4, previous.get(str(k), 0) + shift)) for k in sorted(bad)}
            signature = tuple(levels.values())
            if signature in seen or all(previous.get(k, 0) == v for k, v in levels.items()):
                continue
            seen.add(signature)
            candidate = {**original, "resolutions": {**previous, **levels}}
            try:
                updated = lods.detail_shells(candidate)
            except (ValueError, ArithmeticError):
                continue
            delta = copies[cid] * (lods._count(updated) - lods._count(shells))
            if delta > remaining or _identity(updated) != _identity(shells):
                continue
            if _faults(updated) != (set(), 0):
                continue
            recipes[cid], meshes[cid] = candidate, updated
            remaining -= delta
            record.update(repaired=True, resolutions=levels, triangleDelta=delta)
            break
    return results
