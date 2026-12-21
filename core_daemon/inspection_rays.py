"""Bounded inspection views of complete procedural assemblies.

One acceleration structure per export. No decimation, view-dependent
subsampling of triangles, or reduction of the requested image dimensions.
Pixel centres and normal convention match quality_render.orbit_frame.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .draft_views import _SIZE, _colors
from .quality_render import PAD, SIZE, Frame, _unit, load_scene
from .solid_bake import _bary, _mix, _Scene


@dataclass(frozen=True)
class Projection:
    basis: np.ndarray
    centre: np.ndarray
    span: float


class Inspector:
    def __init__(self, path: Path, *, authoring=False, texture_side=None):
        names = []
        self.materials = []
        self.parts, lo, hi = load_scene(
            path, owners=names, authoring=authoring, texture_side=texture_side, materials=self.materials
        )[:3]
        self.names = tuple(names)
        self.anchor = (lo + hi) * 0.5
        self.radius = np.linalg.norm(hi - lo)
        self.offsets = np.cumsum([0] + [len(p.indices) for p, _ in self.parts])
        mesh = np.empty((self.offsets[-1], 3, 3), np.float32)
        for i, (part, _) in enumerate(self.parts):
            mesh[self.offsets[i] : self.offsets[i + 1]] = (part.points - self.anchor)[part.indices]
        self._tree = _Scene(mesh)
        self._used = [p.points[np.unique(p.indices)] for p, _ in self.parts]

    def orbit(self, azimuth, elevation):
        a, e = np.radians([azimuth, elevation])
        eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        right = np.array([np.cos(a), 0.0, -np.sin(a)])
        basis = np.column_stack([right, np.cross(right, eye), eye])
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for group in self._used:
            view = group @ basis
            lo, hi = np.minimum(lo, view.min(0)), np.maximum(hi, view.max(0))
        return Projection(basis, basis @ ((lo + hi) * 0.5), float(np.max((hi - lo)[:2])))

    def frame(self, azimuth, elevation, *, size, fit_budget=False):
        return self.project(self.orbit(azimuth, elevation), size=size)

    def project(self, camera: Projection, *, size=512, surface=None):
        if not 64 <= size <= _SIZE or not np.isfinite(camera.span) or camera.span <= 0:
            raise ValueError("invalid orthographic inspection projection")
        basis = camera.basis
        scale = size * (1 - 2 * PAD / SIZE) / camera.span
        centre = camera.centre - self.anchor
        z0 = self.radius + np.linalg.norm(centre)
        rgba = np.zeros((size**2, 4), np.uint8)
        depth = np.zeros(size**2, np.float32)
        normal = np.zeros((size**2, 3), np.float32)
        owner = np.zeros(size**2, np.int32)
        # Skip transparent texels without unbounded work on stacked cut-outs.
        for start in range(0, size**2, 65536):
            pix = np.arange(start, min(size**2, start + 65536))
            y, x = np.divmod(pix, size)
            xy = (np.column_stack((x, y)) - (size - 1) * 0.5) / scale
            origin = xy @ basis[:, :2].T + centre + z0 * basis[:, 2]
            for layer in range(16):
                hit = self._tree.hit(origin, np.broadcast_to(-basis[:, 2], origin.shape))
                ids = hit["primID"]
                found = np.flatnonzero(ids >= 0)
                if not len(found):
                    break
                part = np.searchsorted(self.offsets, ids[found], side="right") - 1
                order = part.argsort(kind="stable")
                ordered = part[order]
                edges = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1, len(order)]
                skip = []
                for a, b in itertools.pairwise(edges):
                    pos = found[order[a:b]]
                    k = ordered[a]
                    primitive, shading = self.parts[k]
                    tri = primitive.indices[ids[pos] - self.offsets[k]]
                    weights = _bary(hit, pos)
                    color = _colors(primitive, tri, weights, 2)
                    world = primitive.points[tri]
                    location = _mix(world, weights)
                    if shading is None:
                        p, q, r = world.transpose(1, 0, 2)
                        vectors = np.cross(q - p, r - p)
                    else:
                        vectors = _mix(shading[tri], weights)
                    keep = color[:, 3] > 0
                    draw = pix[pos[keep]]
                    if surface is not None and len(draw):
                        vectors = surface(k, tri, weights, vectors, keep, draw)
                    n = _unit(vectors @ basis)
                    rgba[draw] = color[keep]
                    depth[draw] = ((location[keep] - camera.centre) @ basis[:, 2]) * scale
                    normal[draw] = (n * np.where(n[:, 2:] < 0, -1, 1))[keep]
                    owner[draw] = k + 1
                    if not keep.all():
                        rejected = pos[~keep]
                        origin[rejected] = location[~keep] - self.anchor - basis[:, 2] * (self.radius * 2e-6)
                        skip.append(rejected)
                if not skip:
                    break
                retry = np.concatenate(skip)
                pix, origin = pix[retry], origin[retry]
            else:
                raise ValueError("inspection exceeds transparency depth limit")
        return Frame(
            rgba.reshape(size, size, 4),
            depth.reshape(size, size),
            normal.reshape(size, size, 3),
            owners=owner.reshape(size, size),
        )
