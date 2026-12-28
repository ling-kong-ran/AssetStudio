"""Bounded content cache for immutable procedural geometry and its source identity."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np

from ...memory_cache import MemoryCache
from ...solid_model import construct

_cache = MemoryCache(96 * 1024 * 1024)


def key_for(solids, size, level, resolutions, high, construction_version=2, game_sampling=0):
    # Surface names participate in the mesh. Colour, PBR values, transforms
    # and prototype copies do not. No paths or executable code are stored.
    data = json.dumps(
        (solids, size, level, resolutions, high, construction_version, game_sampling),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return sha256(data.encode()).digest()


def geometry(
    solids, size, *, simplify=0, resolutions=None, high_poly=False, construction_version=2, game_sampling=0
):
    key = key_for(solids, size, simplify, resolutions, high_poly, construction_version, game_sampling)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    shells = tuple(
        construct(
            solids,
            size,
            simplify=simplify,
            resolutions=resolutions,
            high_poly=high_poly,
            construction_version=construction_version,
            game_sampling=game_sampling,
        )
    )
    cost = 0
    for s in shells:
        cost += 384 + 16 * len(s.finishes)
        for array in (s.points, s.faces, s.charts):
            array.setflags(write=False)
            cost += array.nbytes
    _cache.put(key, shells, size=cost)
    return shells


def mesh_digest(shells, *, include_finishes=True):
    """Fingerprint source-order geometry as exported, independent of host endianness."""
    digest = sha256()
    for s in shells:
        metadata = (s.source, s.detail, s.sides, s.smooth, len(s.points), s.finishes if include_finishes else ())
        digest.update(json.dumps(metadata, separators=(",", ":")).encode())
        for data, kind in ((s.points, "<f4"), (s.faces, "<u4"), (s.charts, "<f4")):
            digest.update(np.ascontiguousarray(data, dtype=kind))
    return digest.hexdigest()
