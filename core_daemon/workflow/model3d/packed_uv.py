"""Check the generated UV0 after the float32 atlas and GLB round trip, before baking any textures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...delivery_audit import _geometry, _instances, _mapping
from ...delivery_diagnostics import _triangle_uv_metrics
from ...motion_edit import _append_float32_accessor, _load_glb, _save_glb
from .. import procs

# An island may have a representable long edge but a short edge below one rounding unit in the [0,1] atlas.
# Larger errors, joined faces or an existing textured surface must go back to unwrap.
_UNIT = float(np.finfo(np.float32).eps)


def _representable(xyz, original, atlas):
    """Restore the metric altitude on the rounded corner, preserving both ends of the surviving edge."""
    edges = np.roll(xyz, -1, axis=0) - xyz
    i = int(np.argmax((edges * edges).sum(axis=1)))
    j, k = (i + 1) % 3, (i + 2) % 3
    d = original[j] - original[i]
    if not d.any():
        return None
    base, side = xyz[j] - xyz[i], xyz[k] - xyz[i]
    area2 = np.linalg.norm(np.cross(base, side))
    if not np.isfinite(area2) or area2 <= 0:
        return None
    # Planar unwrap is right handed in Blender. GLB V increases down the texture.
    ideal = original[i] + (d * (base @ side) + np.array([d[1], -d[0]]) * area2) / (base @ base)
    if np.any(np.abs(ideal - original[k]) > _UNIT):
        return None
    center = ideal.astype(np.float32)
    options = [np.nextafter(center, np.float32(-np.inf)), center, np.nextafter(center, np.float32(np.inf))]
    candidates = np.array([(x[0], y[1]) for x in options for y in options], dtype=np.float64)
    order = np.argsort(((candidates - ideal) ** 2).sum(axis=1), kind="stable")
    for pt in candidates[order]:
        if (np.any(pt < 0) or np.any(pt > 1) or np.any(np.abs(pt - original[k]) > _UNIT)
                or d[0] * (pt[1] - original[i, 1]) >= d[1] * (pt[0] - original[i, 0])):
            continue
        trial = original.copy()
        trial[k] = pt
        _, _, valid = _triangle_uv_metrics(xyz, np.array([[0, 1, 2]]), np.array([area2 * .5]), trial, (atlas, atlas))
        if valid[0]:
            return trial
    return None


def _require_isolation(boxes, changed):
    """Even bounding boxes must be disjoint across the atlas, including other primitives and repairs."""
    from scipy.spatial import cKDTree

    low, high = np.concatenate(boxes, axis=0).transpose(1, 0, 2).astype(np.float64)
    centers = (low + high) * .5
    half = (high - low).max(axis=1) * .5
    largest = half.max()
    tree = cKDTree(centers)
    for index in changed:
        procs.check_stop()
        near = np.asarray(tree.query_ball_point(centers[index], half[index] + largest + _UNIT, p=np.inf))
        hit = ((low[near] <= high[index]) & (high[near] >= low[index])).all(axis=1)
        if ((near != index) & hit).any():
            raise ValueError("UV0: a collapsed island touches another chart")


def check(path: Path, atlas: int, *, generated: bool) -> dict:
    """Only a fresh, untextured unwrap owns the affected coordinates. Never mutate input assets."""
    doc = _load_glb(path)
    drawable = set()
    all_boxes, changed, updates = [], [], []
    count = 0
    for _, node, world, _ in _instances(doc.gltf):
        idx = node["mesh"]
        if idx in drawable:
            continue
        drawable.add(idx)
        for pi, prim in enumerate(doc.gltf["meshes"][idx]["primitives"]):
            procs.check_stop()
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            xyz, faces = _geometry(doc, prim, world)
            if not len(faces):
                continue
            mapping = _mapping(doc, prim, len(xyz), faces, {}, {})
            uv, invalid = mapping[:2]
            if not np.isfinite(uv).all():
                raise ValueError(f"mesh {idx} primitive {pi}: non-finite UV0")
            tri = uv[faces]
            bounds = np.stack([tri.min(axis=1), tri.max(axis=1)], axis=1)
            all_boxes.append(bounds)
            if invalid.any():
                rows = np.flatnonzero(invalid)
                where = f"mesh {idx} primitive {pi}: {len(rows)} zero-area UV0 triangles"
                attr = prim["attributes"]
                if (not generated or doc.gltf.get("textures") or "TANGENT" in attr
                        or doc.gltf["accessors"][attr["TEXCOORD_0"]]["componentType"] != 5126):
                    raise ValueError(where)
                counts = np.bincount(faces.ravel())
                output = uv.copy()
                for row in rows:
                    procs.check_stop()
                    vertices = faces[row]
                    if np.any(counts[vertices] != 1):
                        raise ValueError(f"{where}, triangle {row} shares vertices")
                    new = _representable(xyz[vertices], tri[row], atlas)
                    if new is None:
                        raise ValueError(f"{where}, triangle {row} exceeds float32 rounding error")
                    bounds[row, 0] = np.minimum(bounds[row, 0], new.min(axis=0))
                    bounds[row, 1] = np.maximum(bounds[row, 1], new.max(axis=0))
                    output[vertices] = new
                    changed.append(count + int(row))
                updates.append((prim, output))
            count += len(faces)
    if not count:
        raise ValueError("UV0: no triangles to check")
    if changed:
        _require_isolation(all_boxes, changed)
        for prim, uv in updates:
            uv_idx = _append_float32_accessor(doc, uv, "VEC2")
            prim["attributes"]["TEXCOORD_0"] = uv_idx
        procs.check_stop()
        staged = path.with_suffix(".uv.glb")
        _save_glb(doc, staged)
        check(staged, atlas, generated=False)
        staged.replace(path)
    return {"faces": count, "restored": len(changed)}
