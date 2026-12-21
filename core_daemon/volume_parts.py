"""Evidence-gated solid decomposition in a shared orthographic frame.

Decisions are made on occupied cells before surface extraction. Each retained
solid gets its own closed mesh. A material split alone cannot define a part.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import ndimage as ndi


def registered_images(views, camera):
    """Sample only foreground colours, using the inverse of the GLB projection."""
    from .multiview_glb import _VIEWS, _project

    projection = {k: camera[k] for k in ("scales", "bbs", "flip_top")}
    projection.update(origin=[0, 0, 0], scale_world=1, z_origin=0)
    mesh = {"_projection": projection, "topOrientation": "y_horiz" if camera["top_y_horiz"] else "x_horiz"}
    result = {}
    for key, sample in camera["samples"].items():
        rgb, mask = views[key]
        xyz = np.zeros((*sample.shape, 3))
        dims = [i for i in range(3) if i != _VIEWS[key][0]]
        xyz[:, :, dims[0]] = camera["coords"][dims[0]][:, None]
        xyz[:, :, dims[1]] = camera["coords"][dims[1]][None, :]
        uv = _project(mesh, xyz.reshape(-1, 3), key, mask)
        x, y = np.floor(uv).astype(int).T
        x = x.clip(0, mask.shape[1] - 1)
        y = y.clip(0, mask.shape[0] - 1)
        missed = sample.ravel() & ~mask[y, x]
        if missed.any():
            # A downsampled contour pixel may be off by a fraction of a texel.
            # Restrict the neighbourhood instead of sampling the background.
            found = np.flatnonzero(missed)
            for step in (1, 2):
                for dx, dy in ((0, step), (step, 0), (0, -step), (-step, 0)):
                    col = (x[found] + dx).clip(0, mask.shape[1] - 1)
                    row = (y[found] + dy).clip(0, mask.shape[0] - 1)
                    use = mask[row, col]
                    x[found[use]], y[found[use]] = col[use], row[use]
                    found = found[~use]
        result[key] = np.where((mask[y, x] & sample.ravel())[:, None], rgb[y, x], 0).reshape(*sample.shape, 3)
    return result


def _extents(mask):
    return np.array(
        [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i)))[[0, -1]] for i in range(3)]
    )


def _islands(body, samples, minimum):
    """Keep separated masses only when multiple cameras actually see them."""
    from .multiview_glb import _VIEWS

    labels, count = ndi.label(body)
    if count <= 1:
        return []
    sizes = np.bincount(labels.ravel())
    visible = {}
    for name in samples:
        axis, sign, *_ = _VIEWS[name]
        order = np.flip(labels, axis) if sign > 0 else labels
        closest = np.argmax(order > 0, axis=axis, keepdims=True)
        seen = np.bincount(np.take_along_axis(order, closest, axis=axis).ravel(), minlength=count + 1)
        visible[axis] = np.maximum(visible.get(axis, 0), seen)
    output = []
    largest = np.argsort(-sizes[1:], kind="stable") + 1
    for index in largest[1:13]:
        if sizes[index] < minimum:
            break
        axes = [i for i, area in visible.items() if area[index] >= 4]
        if len(axes) >= 2:
            output.append(
                dict(
                    kind="island",
                    confidence=1.0,
                    mask=labels == index,
                    axis=None,
                    evidence=dict(visibleAxes=axes),
                )
            )
    return output


def partition(volume, samples, proposals):
    """Resolve contradictory cuts conservatively, preserving every observed silhouette."""
    from .multiview_glb import _VIEWS

    total = int(volume.sum())
    minimum = max(12, round(total * 0.001))
    remaining = volume.copy()
    merged = volume.copy()
    axes = sorted({_VIEWS[name][0] for name in samples})
    projections = [volume.any(axis=i) for i in axes]
    selected = []
    dropped = Counter()
    for item in proposals:
        if len(selected) >= 15:
            break
        mask = item["mask"]
        size = int(mask.sum())
        if not np.isfinite(item["confidence"]) or item["confidence"] < 0.65 or size < minimum:
            dropped["weak"] += 1
            continue
        if np.any(mask & ~remaining):
            dropped["overlap"] += 1
            continue
        if ndi.label(mask)[1] != 1:
            dropped["disconnected"] += 1
            continue
        remove = item.get("remove")
        if remove is not None and remove.any():
            removed = remove & remaining & ~mask
            trial = merged & ~removed
            if not all(np.array_equal(p, trial.any(axis=i)) for i, p in zip(axes, projections)):
                dropped["silhouette"] += 1
                continue
            if int(remaining.sum()) - int(removed.sum()) - size < minimum:
                dropped["no_core"] += 1
                continue
            remaining[removed] = False
            merged = trial
        if int(remaining.sum()) - size < minimum:
            dropped["no_core"] += 1
            continue
        remaining[mask] = False
        selected.append(item)
    for item in _islands(remaining, samples, minimum):
        if len(selected) >= 15:
            break
        remaining[item["mask"]] = False
        selected.append(item)
    report = dict(
        applied=bool(selected),
        rejected=dict(dropped),
        originalVoxels=total,
        removedVoxels=total - int(merged.sum()),
        components=[],
    )
    if not selected:
        return None, report
    # Name parts by their geometric family then by spatial order. The index
    # is stable under changes to detector confidence or iteration order.
    selected.sort(key=lambda item: (item["kind"], *_extents(item["mask"]).mean(axis=1)))
    selected.insert(0, dict(kind="body", mask=remaining, axis=None, confidence=None, evidence={}))
    return _describe(merged, selected, report)


def _describe(merged, selected, report):
    names = Counter()
    for item in selected:
        kind = item["kind"]
        names[kind] += 1
        name = "Body" if kind == "body" else f"{kind.title()}_{names[kind]:02d}"
        report["components"].append(
            dict(
                name=name,
                kind=kind,
                axis=item["axis"],
                confidence=item["confidence"],
                voxels=int(item["mask"].sum()),
                evidence=item["evidence"],
            )
        )
    return (merged, selected), report


def _fit_rings(points, quads, piece, camera):
    """Denoise sampled circular walls. Keep axial steps, cap interiors and unobserved radii."""
    from .surface_fit import _unsafe_faces

    axis = piece["axis"]
    dims = [i for i in range(3) if i != axis]
    origin = np.array([v[0] for v in camera["coords"]])
    xyz = (points - origin) / camera["vox"]
    evidence = piece["evidence"]
    center = np.asarray(evidence["center"])
    inner = evidence["boreRadius"]
    slices = np.moveaxis(piece["mask"], axis, 0)
    areas = slices.sum(axis=(1, 2))
    radius = np.sqrt(areas / np.pi + inner**2)
    # Do not infer a circular profile from area alone. Check each occupied
    # cross section against the fitted axis and reject clipped/nonround ends.
    u, v = np.ogrid[: slices.shape[1], : slices.shape[2]]
    distance = np.hypot(u - center[0], v - center[1])
    valid = np.zeros(len(areas), dtype=bool)
    for i in np.flatnonzero(areas):
        expected = (distance <= radius[i]) & (distance >= inner)
        valid[i] = radius[i] >= 3.5 and np.count_nonzero(expected ^ slices[i]) <= 0.08 * areas[i]
    offset = xyz[:, dims] - center
    radial = np.linalg.norm(offset, axis=1)
    level = np.rint(xyz[:, axis]).astype(int).clip(0, len(areas) - 1)
    target = radius[level]
    if inner >= 2:
        target = np.where(abs(inner - radial) < abs(target - radial), inner, target)
    # Correct only near-wall vertices, fading smoothly towards flat caps.
    difference = target - radial
    weight = valid[level] * np.clip((0.68 - abs(difference)) / 0.4, 0, 1)
    candidate = points.copy()
    move = camera["vox"] * weight * difference / np.maximum(radial, 1e-6)
    candidate[:, dims] += offset * move[:, None]
    for _ in range(4):
        bad = _unsafe_faces(points, candidate, quads)
        if not bad.any():
            return candidate, int(np.any(candidate != points, axis=1).sum())
        candidate[quads[bad]] = points[quads[bad]]
    return points, 0


def _surface(mask, whole, camera):
    from .voxel_carving import _extract_surface_nets_quads, _resolve_crossings, _taubin_smooth_quads

    bounds = _extents(mask)
    origin = np.maximum(0, bounds[:, 0] - 2)
    crop = tuple(slice(a, b + 3) for a, b in zip(origin, bounds[:, 1]))
    cells = mask[crop]
    others = whole[crop] & ~cells
    # The outer boundary uses the original silhouette. Slightly overlap
    # opposing bevels inside a contact to avoid light leaking through joints.
    field = ndi.distance_transform_edt(~cells) - ndi.distance_transform_edt(cells)
    field = ndi.gaussian_filter(field, 0.42)
    field[others] -= 0.18
    _resolve_crossings(field)
    world = tuple(camera["coords"][i][start] for i, start in enumerate(origin))
    verts, quads = _extract_surface_nets_quads(field, world, (camera["vox"],) * 3)
    if not len(quads):
        raise ValueError("分件后存在空截面")
    raw = verts.copy()
    verts = _taubin_smooth_quads(verts, quads, iterations=2)
    return verts, quads, raw


def _interfaces(groups, metadata):
    """Graph of cell-face contacts, plus a proximal end for one-ended branches."""
    labels = np.zeros_like(groups[0]["mask"], dtype=np.uint8)
    for i, piece in enumerate(groups, 1):
        labels[piece["mask"]] = i
    counts = np.zeros((len(groups) + 1,) * 2, dtype=np.int64)
    seams = []
    for axis in range(3):
        volume = np.moveaxis(labels, axis, 0)
        a, b = volume[:-1], volume[1:]
        seam = (a != b) & (a != 0) & (b != 0)
        np.add.at(counts, (a[seam], b[seam]), 1)
        points = np.argwhere(seam).astype(float)
        points[:, 0] += 0.5
        seams.append((a[seam], b[seam], points[:, np.argsort([axis] + [j for j in range(3) if j != axis])]))
    counts += counts.T.copy()
    for i, (piece, info) in enumerate(zip(groups, metadata), 1):
        info["contacts"] = [
            dict(name=metadata[j - 1]["name"], gridFaces=int(counts[i, j])) for j in np.flatnonzero(counts[i])
        ]
        axis = piece["axis"]
        if piece["kind"] not in ("branch", "support") or axis is None:
            continue
        sections = np.moveaxis(labels, axis, 0)
        first, last = np.flatnonzero((sections == i).any(axis=(1, 2)))[[0, -1]]
        ends = []
        for end, step in ((first, -1), (last, 1)):
            if not 0 <= end + step < len(sections):
                continue
            connection = (sections[end] == i) & (sections[end + step] != 0)
            if connection.sum() >= max(3, 0.18 * (sections[end] == i).sum()):
                center = np.argwhere(connection).mean(axis=0)
                ends.append(np.insert(center, axis, end + step * 0.5))
        if len(ends) == 1:
            piece["joint"] = ends[0]
        elif not ends and len(info["contacts"]) == 1:
            # A side-mounted joint need not lie on the cap. Require a compact
            # single contact patch near one end, never a long shared wall.
            pts = np.concatenate([xyz[(a == i) | (b == i)] for a, b, xyz in seams])
            span = last - first + 1
            center = pts.mean(axis=0)
            if (
                len(pts) >= 4
                and np.ptp(pts[:, axis]) <= 0.4 * span
                and min(center[axis] - first, last - center[axis]) <= 0.27 * span
            ):
                indices = np.floor(pts - pts.min(axis=0)).astype(int)
                patch = np.zeros(indices.max(axis=0) + 1, dtype=bool)
                patch[tuple(indices.T)] = True
                if ndi.label(patch, structure=ndi.generate_binary_structure(3, 2))[1] == 1:
                    piece["joint"] = center


def extract_parts(volume, views, camera, regions):
    from .axial_parts import axial_parts
    from .branch_parts import branch_parts
    from .local_detail import restore_corners
    from .registered_solids import fit_solids

    samples = camera["samples"]
    images = registered_images(views, camera)
    from .multiview_glb import _VIEWS

    solids = fit_solids(volume, images, samples)
    if solids is not None:
        whole, groups = solids
        # A fitted pin may run through a continuous member. Keep both closed
        # solids and disclose the inferred intersection instead of cutting a
        # hidden bore through a part thinner than the pin.
        overlap = sum(int(g["mask"].sum()) for g in groups) - int(whole.sum())
        report = dict(
            applied=True,
            source="registered_solids",
            originalVoxels=int(volume.sum()),
            removedVoxels=int(volume.sum() - whole.sum()),
            intersectingVoxels=overlap,
            rejected={},
            components=[],
        )
        split, report = _describe(whole, groups, report)
    else:
        proposals = []
        if len({_VIEWS[v][0] for v in samples}) == 3:
            proposals.extend(axial_parts(volume, images, samples))
            proposals.extend(branch_parts(volume, images, samples))
        split, report = partition(volume, samples, proposals)
    if not split:
        return None, report
    whole, groups = split
    _interfaces(groups, report["components"])
    vertices, faces, chunks = [], [], []
    start = moved = 0
    for piece, info in zip(groups, report["components"]):
        points, quads, raw = _surface(piece["mask"], whole, camera)
        if piece["kind"] == "radial":
            points, info["fittedVertices"] = _fit_rings(points, quads, piece, camera)
        elif regions:
            points, count = restore_corners(points, raw, quads, camera, regions)
            moved += count
        vertices.append(points)
        faces.append(quads + start)
        chunk = dict(
            name=info["name"], kind=piece["kind"], axis=piece["axis"], start=start, stop=start + len(points)
        )
        if "joint" in piece:
            base = np.array([v[0] for v in camera["coords"]])
            chunk["joint"] = base + camera["vox"] * piece["joint"]
        if piece["kind"] == "radial":
            axes = [i for i in range(3) if i != piece["axis"]]
            center = np.array([camera["coords"][i][0] for i in axes]) + camera["vox"] * np.array(
                piece["evidence"]["center"]
            )
            joint = (points.max(axis=0) + points.min(axis=0)) * 0.5
            joint[axes] = center
            chunk["joint"] = joint
        chunks.append(chunk)
        start += len(points)
    report["localVertices"] = moved
    return (np.vstack(vertices), np.vstack(faces), chunks, whole), report


def set_pivots(vertices, chunks, report, ground, origin, scale):
    """Transform contact points to the same units and origin as the full assembly."""
    for index, (chunk, item) in enumerate(zip(chunks, report["components"])):
        piece = vertices[chunk["start"] : chunk["stop"]]
        pivot = (piece.min(axis=0) + piece.max(axis=0)) * 0.5
        mode = "bounds_center"
        if index == 0:
            pivot[2] = ground
            mode = "base"
        elif "joint" in chunk:
            pivot = (chunk.pop("joint") - origin) * scale + [0, 0, ground]
            mode = (
                "fitted_axis"
                if item["kind"] == "radial" or item.get("evidence", {}).get("crossingAxis")
                else "contact"
            )
        if item["axis"] is not None:
            item["axisYUp"] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]][item["axis"]]
        chunk["pivot"] = pivot.tolist()
        item["pivotYUp"] = [float(pivot[0]), float(pivot[2]), -float(pivot[1])]
        item["pivotMode"] = mode
