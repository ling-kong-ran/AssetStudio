"""Compare delivered geometry to its own near LOD from fixed world cameras."""

from __future__ import annotations

import cv2
import numpy as np

from .delivery_audit import _instances, _geometry
from .motion_edit import _load_glb


def _surfaces(path):
    doc = _load_glb(path)
    for _, node, world, _ in _instances(doc.gltf):
        for prim in doc.gltf["meshes"][node["mesh"]]["primitives"]:
            points, faces = _geometry(doc, prim, world)
            yield points[faces]


def review_lods(folder, lods):
    """Compare the silhouettes without re-fitting the scale or framing per LOD.

    A score reflects only the outlines. Material fidelity, hidden surfaces and
    interior holes still require colour and clay inspection.
    """
    size = 448
    cameras = {
        "front": np.array([[1, 0, 0], [0, 1, 0]]).T,
        "right": np.array([[0, 0, 1], [0, 1, 0]]).T,
        "top": np.array([[0, 0, 1], [1, 0, 0]]).T,
        "threeQuarter": np.array([[1, 0, -1], [-0.5, 1.2, -0.5]]).T,
    }
    anchors = {}
    warnings = []
    for level in lods:
        triangles = np.concatenate(list(_surfaces(folder / level["file"])))
        scores = {}
        for name, axes in cameras.items():
            projection = triangles.reshape(-1, 3) @ (axes / np.linalg.norm(axes, axis=0))
            if name in anchors:
                origin, scale, reference = anchors[name]
            else:
                lo = projection.min(0)
                extent = projection.max(0) - lo
                origin = lo + extent / 2
                scale = 0.90 * size / max(float(extent.max()), 1e-10)
            screen = (
                np.rint((projection - origin) * scale + (size - 1) / 2).astype(np.int32).reshape(-1, 3, 2)
            )
            mask = np.zeros((size, size), np.uint8)
            for tri in screen:
                cv2.fillConvexPoly(mask, tri, 1)
            if name not in anchors:
                anchors[name] = (origin, scale, mask)
                reference = mask
            scores[name] = round(
                float(100 * np.count_nonzero(mask & reference) / max(1, np.count_nonzero(mask | reference))), 2
            )
        level["silhouetteVsLod0"] = scores
        worst = min(scores, key=scores.get)
        if scores[worst] < 95:
            warnings.append(
                f"LOD{level['level']} 的 {worst} 轮廓与 LOD0 重合度为 {scores[worst]}%，请复核局部减面。"
            )
    if len(lods) >= 2:
        from pathlib import Path
        from .stage_quality import check_lods

        lod_paths = [Path(folder) / lv["file"] for lv in lods]
        base_t = max(1, int(lods[0].get("triangles") or 1))
        ratios = [
            float(lv.get("target") or base_t) / float(base_t) if lv.get("level") else 1.0
            for lv in lods
        ]
        rep = check_lods(lod_paths, ratios)
        for lv, row in zip(lods, rep["metrics"]["levels"]):
            lv["lodQuality"] = row
        for defect in rep["defects"]:
            warnings.append(f"LOD 质量检查未通过：{defect}")
    return warnings
