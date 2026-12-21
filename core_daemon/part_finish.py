"""Split world-space texture charts into independently pivoted GLB parts."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _linear(rgb):
    # glTF COLOR_0 is linear and multiplies the white PBR base color.
    rgb = np.clip(np.asarray(rgb) / 255, 0, 1)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _paint(points, centers, colors, area):
    """Extend broad paint regions, without transferring individual image pixels.

    Pool observations on a coarse 3D grid local to this part. Area-weighted
    medians prevent dense tessellation or thin printed strokes dominating a
    swatch. Interpolate nearby swatches, including around corners, in 3D.
    """
    origin = points.min(axis=0)
    scale = np.ptp(points, axis=0).max() / 8
    cells = np.clip(((centers - origin) / scale).astype(int), 0, 7)
    key = cells @ [64, 8, 1]
    keys, group = np.unique(key, return_inverse=True)
    weight = np.bincount(group, area)
    location = np.column_stack([np.bincount(group, c * area) for c in centers.T]) / weight[:, None]
    median = np.empty((len(keys), 3))
    thresholds = np.cumsum(weight) - weight / 2
    for j, channel in enumerate(colors.T):
        order = np.lexsort((channel, group))
        median[:, j] = channel[order[np.searchsorted(np.cumsum(area[order]), thresholds)]]
    count = min(len(keys), 12)
    tree = cKDTree(location)
    rgb = np.empty_like(points)
    # Neighbouring samples of the same paint reinforce one another. This
    # limits the grey fringe produced by averaging two different pigments.
    separation = median[:, None, :] - median[None, :, :]
    affinity = np.exp(-np.sum(separation**2, axis=2) / (2 * 40**2))
    for start in range(0, len(points), 16384):
        block = slice(start, start + 16384)
        distances, ids = tree.query(points[block], k=range(1, count + 1))
        influence = np.sqrt(weight[ids]) / (0.5 + (distances / scale) ** 2) ** 2
        support = np.einsum("ijk,ik->ij", affinity[ids[:, :, None], ids[:, None, :]], influence)
        influence *= support**1.5
        rgb[block] = np.einsum("ij,ijk->ik", influence, median[ids]) / influence.sum(axis=1, keepdims=True)
    return _linear(rgb)


class PartCharts:
    """Collect charts after global projection, then rebase only at serialization."""

    def __init__(self, parts, vertices, faces, centers, area):
        self.vertices, self.centers, self.area = vertices, centers, area
        self.samples = np.zeros((len(faces), 3), np.uint8)
        self.observed = np.zeros(len(faces), bool)
        self.hidden = np.zeros(len(faces), bool)
        self.parts = []
        self.families = []
        owners = np.full(len(vertices), -1, dtype=np.int32)
        names = set()
        if not isinstance(parts, (list, tuple)) or not all(isinstance(p, dict) for p in parts):
            raise ValueError("Expected a list of mesh part descriptors")
        for i, part in enumerate(parts):
            name = part.get("name")
            pivot = np.asarray(part.get("pivot"), dtype=float)
            start, stop = part.get("start"), part.get("stop")
            if (
                not isinstance(name, str)
                or not name.strip()
                or name in names
                or pivot.shape != (3,)
                or not np.isfinite(pivot).all()
                or not all(
                    isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in (start, stop)
                )
                or not 0 <= start < stop <= len(vertices)
                or (owners[start:stop] >= 0).any()
            ):
                raise ValueError("Invalid mesh part name, pivot or vertex range")
            names.add(name)
            owners[start:stop] = i
            self.parts.append((name, pivot, start, stop))
            self.families.append((part.get("kind"), part.get("axis")))
        self.owner = owners[faces[:, 0]]
        if (
            (owners < 0).any()
            or (owners[faces] != self.owner[:, None]).any()
            or len(np.unique(self.owner)) != len(self.parts)
        ):
            raise ValueError("Each triangle must belong to exactly one nonempty mesh part")
        self.charts = [[] for _ in self.parts]

    def _peer_paint(self, target):
        """Allow a single tint only for a consensus of parallel repeated parts.

        Compare *all* qualifying observed peers. A multicolored peer or
        conflicting tints veto the estimate. Never propagate another guess.
        """
        kind, axis = self.families[target]
        if not kind or axis not in (0, 1, 2):
            return None
        _, _, start, stop = self.parts[target]
        points = self.vertices[start:stop]
        extent = np.ptp(points, axis=0)
        base = points[:, axis].min()
        names, tints = [], []
        for j, (name, _, start, stop) in enumerate(self.parts):
            if j == target or self.families[j] != (kind, axis):
                continue
            other = self.vertices[start:stop]
            size = np.ptp(other, axis=0)
            # Allow small variations across a thin section. Require the
            # same axial span and level, excluding similarly shaped tiers.
            if (
                np.any(np.minimum(extent, size) < 0.8 * np.maximum(extent, size))
                or abs(size[axis] - extent[axis]) > 0.08 * extent[axis]
                or abs(other[:, axis].min() - base) > 0.08 * extent[axis]
            ):
                continue
            own = self.owner == j
            seen = own & self.observed
            if self.area[seen].sum() < 0.10 * self.area[own].sum():
                continue
            low, tint, high = np.percentile(self.samples[seen], [10, 50, 90], axis=0)
            if np.any(high - low > 32):
                return None
            names.append(name)
            tints.append(tint)
        if len(tints) >= 2 and np.max(np.ptp(tints, axis=0)) <= 18:
            return _linear(np.median(tints, axis=0)), names
        return None

    def observe(self, group, pixels, indices, rgb, mask):
        # Reuse the same foreground-tested, unoccluded triangle centers as
        # camera selection. Additional interior samples suppress isolated ink
        # on large faces. Never sample the background through a mask hole.
        corners = pixels[indices]
        center = corners.mean(axis=1)
        x, y = np.floor(center).astype(int).T
        paint = rgb[y, x]
        large = np.ptp(corners, axis=1).max(axis=1) > 4
        if large.any():
            offsets = (corners[large] - center[large, None]) * 0.45
            xy = center[large, None] + np.concatenate([offsets, -offsets], axis=1)
            x, y = np.floor(xy).astype(int).transpose(2, 0, 1)
            inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
            x, y = x.clip(0, mask.shape[1] - 1), y.clip(0, mask.shape[0] - 1)
            base = paint[large, None]
            samples = np.where((inside & mask[y, x])[..., None], rgb[y, x], base)
            paint[large] = np.median(np.concatenate([base, samples], axis=1), axis=1)
        self.samples[group], self.observed[group] = paint, True

    def add(self, group, ids, normals, uv, indices, material):
        if material is None:
            self.hidden[group] = True
        # np.unique produced sorted global vertex IDs. A part's vertices
        # are contiguous within this chart even if its faces are interleaved.
        owners = self.owner[group]
        for i in np.unique(owners):
            _, _, start, stop = self.parts[i]
            lo, hi = np.searchsorted(ids, (start, stop))
            self.charts[i].append(
                (ids[lo:hi], normals[lo:hi], uv[lo:hi], indices[owners == i] - lo, material)
            )

    def write(self, writer, *, metallic, roughness):
        components, materials = [], {}
        inferred = np.zeros(len(self.area), bool)
        peers = np.zeros(len(self.area), bool)
        peer_sources = {}
        missing = np.zeros(len(self.area), bool)
        for i, (name, pivot, start, stop) in enumerate(self.parts):
            unseen = []
            for ids, normals, uv, indices, material in self.charts[i]:
                if material is None:
                    unseen.append((ids, normals, uv, indices))
                else:
                    writer.primitive(self.vertices[ids] - pivot, normals, uv, indices, material)
            if unseen:
                # Pack all unobserved directions together. Keep chart boundaries
                # for normals/UVs, but avoid one draw call per axis or paint.
                ids, normals, uv, indices = zip(*unseen)
                offsets = np.cumsum([0] + [len(v) for v in ids[:-1]])
                ids = np.concatenate(ids)
                indices = np.vstack([tri + offset for tri, offset in zip(indices, offsets)])
                seen = (self.owner == i) & self.observed
                hidden = (self.owner == i) & self.hidden
                colors = None
                if seen.any():
                    colors = _paint(
                        self.vertices[start:stop], self.centers[seen], self.samples[seen], self.area[seen]
                    )[ids - start]
                elif (estimate := self._peer_paint(i)) is not None:
                    tint, peer_sources[name] = estimate
                    peers |= hidden
                    colors = np.broadcast_to(tint, (len(ids), 3))
                if colors is None:
                    missing |= hidden
                else:
                    inferred |= hidden
                source = "inferred" if colors is not None else "unobserved"
                if source not in materials:
                    materials[source] = writer.material(
                        "Local paint" if colors is not None else "Unobserved",
                        color=[255, 255, 255] if colors is not None else None,
                        metallic=metallic,
                        roughness=roughness,
                        source=source,
                    )
                writer.primitive(
                    self.vertices[ids] - pivot,
                    np.vstack(normals),
                    np.vstack(uv),
                    indices,
                    materials[source],
                    colors=colors,
                )
            components.append((name, pivot, writer.primitives))
            writer.primitives = []
        stats = {
            "partNames": [part[0] for part in self.parts],
            "meshCount": len(self.parts),
            "peerColorSources": peer_sources,
        }
        for label, mask in (("inferredColor", inferred), ("peerInferred", peers), ("noEvidence", missing)):
            stats[label + "Triangles"] = int(mask.sum())
            stats[label + "AreaPct"] = round(float(self.area[mask].sum() / self.area.sum() * 100), 2)
        return components, stats
