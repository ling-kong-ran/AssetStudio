"""Compare the two sides of split edges on a static mesh, independently of silhouette scores."""

from __future__ import annotations

import numpy as np


def _unit(values):
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.where(norm > 1e-12, norm, np.nan)


class SurfaceSeams:
    """Keep boundary samples only. Match exact positions within a single mesh instance.

    The test excludes creases, open boundaries and non-manifold junctions. A
    colour step might be an intentional coating change. Report it separately
    from discontinuous shading and never use either as a reconstruction score.
    """

    def __init__(self):
        self.edges = []
        self.checked = 0
        self.limited = False

    def add(self, points, faces, normals, sample, material=None):
        # Bound the secondary diagnostic on large triangle soups.
        self.checked += len(faces)
        if self.checked > 100_000:
            self.limited = True
            self.edges.clear()
            return
        edge = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        key = np.sort(edge, axis=1).astype(np.int64) @ [len(points), 1]
        _, ix, count = np.unique(key, return_index=True, return_counts=True)
        keep = ix[count == 1]
        if not len(keep):
            return
        edge = edge[keep]
        a, b, c = points[faces[keep // 3]].transpose(1, 0, 2)
        direction = _unit(np.cross(b - a, c - a))
        endpoints = points[edge]
        smooth = _unit(normals[edge]) if normals is not None else np.full_like(endpoints, np.nan, dtype=float)
        rgb = sample(edge) if sample is not None else np.full((len(edge), 3), np.nan)
        # glTF material indices are shared across primitives in a document.
        # Unspecified slots remain unclassified for legacy callers.
        slots = np.full(len(edge), -1 if material is None else material, dtype=np.int64)
        self.edges.append((endpoints, direction, smooth, rgb, slots))

    def summary(self):
        if self.limited:
            return {"status": "triangle_limit"}
        if not self.edges:
            return {"status": "no_split_edges", "smoothEdges": 0}
        points, faces, normals, colors, slots = map(np.concatenate, zip(*self.edges))
        coords, ids = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
        ids = ids.reshape(-1, 2)
        key = np.sort(ids, axis=1) @ [len(coords), 1]
        order = np.argsort(key)
        _, starts, count = np.unique(key[order], return_index=True, return_counts=True)
        index = starts[count == 2]
        a, b = order[index], order[index + 1]
        keep = (ids[a] == ids[b, ::-1]).all(axis=1)
        keep &= np.einsum("ij,ij->i", faces[a], faces[b]) >= np.cos(np.radians(15))
        a, b = a[keep], b[keep]
        if not len(a):
            return {"status": "no_split_edges", "smoothEdges": 0}
        length = np.linalg.norm(points[a, 0] - points[a, 1], axis=1)
        cosine = np.einsum("ijk,ijk->ij", normals[a], normals[b, ::-1])
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean(axis=1)
        color_step = np.abs(colors[a] - colors[b]).mean(axis=1) * 255
        known = (slots[a] >= 0) & (slots[b] >= 0)
        same = slots[a] == slots[b]

        def measure(values, threshold, subset=None):
            valid = np.isfinite(values)
            if subset is not None:
                valid &= subset
            if not valid.any():
                return None
            weight = length[valid]
            samples = values[valid]
            return {
                "sampledEdges": len(samples),
                "mean": round(float(np.average(samples, weights=weight)), 3),
                "peak": round(float(np.max(samples)), 3),
                "threshold": threshold,
                "aboveThresholdLengthPct": round(
                    100 * float(weight[samples > threshold].sum() / weight.sum()), 2
                ),
            }

        return {
            "status": "measured",
            "smoothEdges": len(a),
            "normalAngleDeg": measure(angle, 10),
            "baseColorStep8bit": measure(color_step, 32),
            "sameMaterialBaseColorStep8bit": measure(color_step, 32, known & same),
            "crossMaterialBaseColorStep8bit": measure(color_step, 32, known & ~same),
        }
