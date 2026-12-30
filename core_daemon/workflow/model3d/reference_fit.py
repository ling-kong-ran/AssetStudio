"""Fit a perspective camera to visible triangles without changing the drawing or material maps.

All poses use world metres, with focal length in fractions of the reference width.
The reference supplies line evidence, silhouettes and feature locations, never texture pixels.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ... import fidelity
from ...delivery_audit import _geometry, _instances
from ...motion_edit import _load_glb
from ...solid_bake import _array, _mix, _Scene
from .blockout import _basis


def camera_values(camera):
    image = camera["image"]
    scale = image["scale"]
    return np.array(
        [camera["azimuthDeg"], camera["elevationDeg"], 1 / (camera["distance"] * scale), scale, *image["offset"]],
        float,
    )


def as_camera(camera, x):
    az, elevation, inverse, scale, cx, cy = map(float, x)
    w, h = camera["image"]["aspect"]
    return {
        **camera,
        "azimuthDeg": az,
        "elevationDeg": elevation,
        "fovDeg": math.degrees(2 * math.atan(inverse * h / w / 2)),
        "distance": 1 / (scale * inverse),
        "image": {**camera["image"], "scale": scale, "offset": [cx, cy]},
    }


def project(pts, target, x, aspect):
    """Continuous coordinates in fractions of the image width, +Y down."""
    az, el, inverse, scale, cx, cy = x
    r, u, e = _basis(az, el)
    q = pts - target
    depth = np.maximum(1.0e-5, 1 / scale - inverse * (q @ e))
    return (q @ np.column_stack((r, -u))) / depth[..., None] + [cx, cy * aspect]


def _rays(target, x, size):
    w, h = size
    az, el, inverse, scale, cx, cy = x
    r, u, e = _basis(az, el)
    offset = target + e / (scale * inverse)
    i = (np.arange(w) + 0.5) / w - cx
    j = ((np.arange(h) + 0.5) - cy * h) / w
    direction = (r * i[:, None] - u * j[:, None, None]) * inverse - e
    return offset, _array(direction.reshape(-1, 3))


class Triangles:
    def __init__(self, triangles, labels, owners, slots, materials=None):
        self.triangles = _array(triangles)
        self.nodes = np.asarray(labels, np.int32)
        self.owners = owners
        self.slots = np.asarray(slots, np.int32)
        self.materials = materials
        self.tree = None
        self._supports = {}

    def support(self, index):
        """Convex support of a placement, reusable for every camera and projected extent."""
        from scipy.spatial import ConvexHull, QhullError

        if index not in self._supports:
            # Qhull accepts repeated seam and triangle corners directly. Sorting
            # millions of structured XYZ rows dominates the cost on high-poly inputs.
            xyz = self.triangles[self.nodes == index].reshape(-1, 3)
            if len(xyz) > 8:
                try:
                    xyz = xyz[ConvexHull(xyz).vertices]
                except QhullError:
                    from ...mesh_clearance import _weld

                    xyz, _ = _weld(xyz)
            self._supports[index] = xyz
        return self._supports[index]

    def projected_bounds(self, target, x, aspect):
        """Exact perspective extrema including the back and off-screen geometry."""
        az, el, inverse, scale, cx, cy = x
        right, up, eye = _basis(az, el)
        target = np.asarray(target, float)
        vertices = self.triangles.reshape(-1, 3)
        # For positive depth, a projected line segment is still a segment.
        # Reuse the existing convex hulls if all nodes were measured. With
        # near-plane clipping the extremum can lie inside a projected edge.
        if self.owners and len(self._supports) == len(self.owners):
            support = np.concatenate([self._supports[i] for i in range(len(self.owners))])
            if len(support) and np.min(1 / scale - inverse * ((support - target) @ eye)) > 1.0e-5:
                vertices = support
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for start in range(0, len(vertices), 131072):
            delta = vertices[start : start + 131072] - target
            depth = np.maximum(1.0e-5, 1 / scale - inverse * np.einsum("ij,j->i", delta, eye))
            for j, direction in enumerate((right, -up)):
                axis = np.einsum("ij,j->i", delta, direction) / depth
                lo[j] = min(lo[j], axis.min())
                hi[j] = max(hi[j], axis.max())
        offset = [cx, cy * aspect]
        return lo + offset, hi + offset

    @classmethod
    def load(cls, path):
        doc = _load_glb(Path(path))
        meshes = doc.gltf["meshes"]
        points, labels, owners, slots = [], [], [], []
        for _, node, world, _ in _instances(doc.gltf):
            idx = len(owners)
            owners.append(node["name"])
            for prim in meshes[node["mesh"]]["primitives"]:
                xyz, faces = _geometry(doc, prim, world)
                points.append(xyz[faces])
                labels.append(np.full(len(faces), idx, np.int32))
                slots.append(np.full(len(faces), int(prim.get("material", -1)), np.int32))
        return cls(np.vstack(points), np.concatenate(labels), owners, np.concatenate(slots),
                   materials=doc.gltf.get("materials"))

    def trace(self, target, x, size):
        w, h = size
        offset, rays = _rays(target, x, size)
        eye = np.broadcast_to(offset, rays.shape)
        if self.tree is None:
            self.tree = _Scene(self.triangles)
        result = self.tree.hit(eye, rays)
        return result["primID"].reshape(h, w), result

    def points(self, hit, idx):
        a, b = hit["u"][idx], hit["v"][idx]
        return _mix(self.triangles[hit["primID"][idx]], np.column_stack([1 - a - b, a, b]))


class Projection:
    """One BVH per rigid piece. Inverse rays share depth even after anisotropic scaling."""

    def __init__(self, geo, hulls):
        self.solids = []
        for i, hull in enumerate(hulls):
            faces = np.flatnonzero(geo.nodes == i)
            self.solids.append((_Scene(geo.triangles[faces]), faces, hull))

    def sample(self, index, transform, target, x, size, rays):
        """Intersect one transformed placement while keeping the camera's depth parameter."""
        w, h = size
        eye, dirs = rays
        scene, faces, hull = self.solids[index]
        screen = project(hull @ transform[:, :3].T + transform[:, 3], target, x, h / w) * w
        x0, y0 = np.clip(np.floor(screen.min(0) - 1), 0, size).astype(int)
        x1, y1 = np.clip(np.ceil(screen.max(0) + 1), 0, size).astype(int)
        if x1 <= x0 or y1 <= y0:
            return None
        px = (np.arange(y0, y1)[:, None] * w + np.arange(x0, x1)).ravel()
        inv = np.linalg.inv(transform[:, :3])
        origin = (eye - transform[:, 3]) @ inv.T
        # Normalizing here would change t for a scaled object and put its
        # hits in a different depth space from the rest of the assembly.
        local = dirs[px] @ inv.astype(np.float32).T
        result = scene.hit(np.broadcast_to(origin, local.shape), local)
        return px, faces, result


def front_hits(samples, depth):
    """Keep only the nearest hit per pixel, even when each instance has its own local BVH."""
    for index, sample in enumerate(samples):
        if sample is None:
            continue
        px, faces, result = sample
        keep = (result["primID"] >= 0) & (result["tfar"] < depth[px])
        dst = px[keep]
        depth[dst] = result["tfar"][keep]
        yield index, dst, faces, result, keep


class MovingView(Projection):
    """Keep source triangles to recover surface points while proposing transforms.

    Every accepted candidate is measured again on the full reassembled mesh with the ordinary camera.
    """

    def __init__(self, geo, hulls):
        super().__init__(geo, hulls)
        self.geo = geo

    def pose(self, matrices):
        self.transforms = matrices
        return self

    def trace(self, target, x, size):
        w, h = size
        rays = _rays(target, x, size)
        depth = np.full(w * h, np.inf, np.float32)
        hit = {
            "primID": np.full(w * h, -1, np.int32),
            "u": np.zeros(w * h, np.float32),
            "v": np.zeros(w * h, np.float32),
        }
        samples = (self.sample(i, t, target, x, size, rays) for i, t in enumerate(self.transforms))
        for _, dst, faces, result, keep in front_hits(samples, depth):
            hit["primID"][dst] = faces[result["primID"][keep]]
            for key in ("u", "v"):
                hit[key][dst] = result[key][keep]
        return hit["primID"].reshape(h, w), hit

    def points(self, hit, idx):
        pts = self.geo.points(hit, idx)
        m = self.transforms[self.geo.nodes[hit["primID"][idx]]]
        return np.einsum("ijk,ik->ij", m[:, :, :3], pts) + m[:, :, 3]


def _edge(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def frame_candidates(geo, target, initial, support, ref, check):
    """Register the lens again after contact constraints change a pose.

    Cross-correlating both boundaries on overscanned ray hits lets all
    principal points share one depth pass per focal length. Keep the eye
    and target fixed. Reject cropping even a single support vertex.
    """
    w, h = ref.size
    pad = max(2, round(min(w, h) * 0.023))
    dims = np.array([w, h])
    large = dims + 2 * pad
    ratio = w / large[0]
    ref_edge = _edge(ref.mask)
    mask = ref.mask.astype(np.float32)
    edge = ref_edge.astype(np.float32)
    sigma = max(1.0, min(w, h) * 0.009)
    base = project(support, target, initial, ref.aspect) * w
    principal = initial[4:] * dims
    # A window starting at (u,v) moves the principal point by pad-(u,v).
    offsets = pad - np.arange(2 * pad + 1)
    candidates = []

    def proximity(binary):
        gaps = cv2.distanceTransform((~binary).astype(np.uint8), cv2.DIST_L2, 3)
        return np.exp(-np.square(gaps / sigma) * 0.5)

    def correlate(a, b):
        return cv2.matchTemplate(a, b, cv2.TM_CCORR)

    ref_dist = proximity(ref_edge)
    for zoom in (1.0, 0.985, 1.015, 0.97, 1.03):
        check()
        screen = (base - principal) * zoom + principal
        lower, upper = 1.0 - screen.min(0), dims - 1.0 - screen.max(0)
        inside = (offsets[:, None] >= lower) & (offsets[:, None] <= upper)
        legal = inside[:, 1, None] & inside[None, :, 0]
        if not legal.any():
            continue
        x = initial.copy()
        x[2] /= zoom * ratio
        x[3] *= zoom * ratio
        x[4:] = (principal + pad) / large
        projected = geo.trace(target, x, tuple(large))[0] >= 0
        contour = _edge(projected)
        both = correlate(projected.astype(np.float32), mask)
        iou = both / np.maximum(1.0, mask.sum() + projected.sum() - both)
        forward = correlate(contour.astype(np.float32), ref_dist) / max(1, contour.sum())
        back = correlate(proximity(contour), edge) / max(1, edge.sum())
        agreement = 2 * forward * back / np.maximum(forward + back, 1e-6)
        scores = np.where(legal, 0.7 * iou + 0.3 * agreement, -1.0)
        v, u = np.unravel_index(np.argmax(scores), scores.shape)
        pose = initial.copy()
        pose[2] /= zoom
        pose[3] *= zoom
        pose[4:] += np.array([offsets[u], offsets[v]]) / dims
        candidates.append((float(scores[v, u]), pose))
    return [x for _, x in sorted(candidates, key=lambda t: -t[0])]


def _coords(sel, w):
    return np.column_stack([sel % w, sel // w]).astype(float) + 0.5


class Silhouette:
    def __init__(self, mask, w):
        h = max(1, round(w * mask.shape[0] / mask.shape[1]))
        if h < 32 or w * h > 1_500_000:
            raise ValueError("reference aspect ratio outside alignment limits")
        self.size = w, h
        self.aspect = mask.shape[0] / mask.shape[1]
        self.mask = cv2.resize(mask.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST) > 0
        self.edge = _coords(np.flatnonzero(_edge(self.mask)), w)
        self.index = cKDTree(self.edge)
        if not len(self.edge) or not 0.01 < self.mask.mean() < 0.95:
            raise ValueError("insufficient reference silhouette")

    def match(self, ids):
        mask = ids >= 0
        w, _h = self.size
        idx = np.flatnonzero(_edge(mask))
        if len(idx) < 4:
            raise ValueError("empty projected silhouette")
        contour = _coords(idx, w)
        forward = self.index.query(contour)[0]
        reverse = cKDTree(contour).query(self.edge)[0]
        loss = (np.minimum(forward, 0.08 * w).mean() + np.minimum(reverse, 0.08 * w).mean()) * 0.5
        iou = np.count_nonzero(self.mask & mask) / max(1, np.count_nonzero(self.mask | mask))
        return float(loss + 0.2 * w * (1 - iou)), float(iou)


class Reference(Silhouette):
    def __init__(self, rgb, mask, w):
        super().__init__(mask, w)
        self.rgb = cv2.resize(rgb.astype(np.uint8), self.size, interpolation=cv2.INTER_AREA)

    @classmethod
    def load(cls, path, w):
        return cls(*fidelity.load_view(path, is_ref=True), w)


def _pose_prior(x, lines):
    if not lines:
        return x.copy()
    az = lines["azimuthMod90"]
    return np.asarray(
        [
            az + 90 * round((x[0] - az) / 90),
            lines["elevationDeg"],
            max(0.025, lines["inverseFocalWidths"]),
            x[3],
            *lines["principal"],
        ]
    )


def estimate_proportions(geo, components, ref, camera, lines):
    """Require evidence in the line families AND the measured part extents.

    Height and perspective are coupled in a single view. Fit the depth ratio
    as a nuisance variable, keeping orthogonal footprints and part scales in
    the horizontal plane unchanged. The caller must still recheck all seats.
    """
    base = camera_values(camera)
    if not lines or len(geo.owners) < 8:
        return base, 1.0
    landmarks = anchors(geo, components, ref)
    if landmarks is None or len(landmarks[1]) < 8:
        return base, 1.0
    target = np.array(camera["target"], dtype=float)
    fit = scaled_fit(base, target, ref, landmarks, lines)

    def error(pose):
        e = anchor_error(pose, landmarks, target, ref.aspect)
        return np.minimum(abs(e), 0.08).mean()

    if error(fit) >= 0.97 * error(np.r_[base, 1.0, 1.0]):
        return base, 1.0
    result = fit[:6].copy()
    result[1:3] = 0.6 * fit[1:3] + 0.4 * base[1:3]
    return result, 1.0 + 0.65 * (fit[6] - 1.0)


def visible_extents(nodes, ids, projected, boxes, slack):
    """Weight observed ends falling short of a corresponding image footprint.

    A bounding box from the planner describes a visible region. Only use
    ends that the depth test actually saw and where the two rectangles
    overlap. A box extending beyond a hidden end is not size evidence.
    """
    h, w = ids.shape
    count = len(projected)
    rows, cols = np.nonzero(ids >= 0)
    owners = nodes[ids[rows, cols]]
    lo = np.full((count, 2), max(w, h), dtype=int)
    hi = np.zeros((count, 2), dtype=int)
    xy = np.column_stack((cols, rows))
    np.minimum.at(lo, owners, xy)
    np.maximum.at(hi, owners, xy)
    seen = np.column_stack((lo, hi + 1))
    size = np.maximum(1, projected[:, 2:] - projected[:, :2])
    extent = np.maximum(1, boxes[:, 2:] - boxes[:, :2])
    shared = np.minimum(boxes[:, 2:], projected[:, 2:]) - np.maximum(boxes[:, :2], projected[:, :2])
    valid = (
        (np.bincount(owners, minlength=count) >= max(24, w * h * 0.00012))
        & (shared > 0.42 * np.minimum(size, extent)).all(1)
        & (extent < 3.25 * size).all(1)
    )
    visible = abs(seen - projected) <= np.maximum(3, np.tile(size, 2) * 0.09)
    delta = (boxes - projected) * [-1, -1, 1, 1]
    reach = (delta > 0) & (delta < np.maximum(np.tile(size, 2) * 0.85, w * 0.045))
    return slack * valid[:, None] * visible * reach


def anchors(geo, components, ref):
    places = {p["id"]: p for c in components.values() for p in c["placements"]}
    points = []
    destinations = []
    for i, name in enumerate(geo.owners):
        p = places[name]
        if not p.get("imageBox"):
            continue
        frame = np.array(p["imageBox"]) * [1, ref.aspect, 1, ref.aspect]
        if (frame[2:] <= frame[:2]).any():
            continue
        pts = geo.support(i)
        if not len(pts):
            continue
        points.append(pts)
        destinations.append(frame)
    if not points:
        return None
    boundaries = np.cumsum([0] + list(map(len, points)))[:-1]
    return np.vstack(points), boundaries, np.array(destinations)


def anchor_error(params, landmarks, target, aspect):
    xyz, starts, boxes = landmarks
    x = params[:6]
    pos = (xyz - target) * [1.0, params[6], params[7]] + target
    px = project(pos, target, x, aspect)
    a, b = np.minimum.reduceat(px, starts, axis=0), np.maximum.reduceat(px, starts, axis=0)
    delta = np.column_stack((a, b)) - boxes
    # A reference rectangle can describe only the visible fragment. Avoid
    # pulling the hidden half of a body through its mounting face.
    return delta


def scaled_fit(base, target, ref, landmarks, lines):
    from scipy.optimize import least_squares

    prior = _pose_prior(base, lines)
    anchor_scale = np.array([6.0, 9.0, 0.24, 0.028, 0.10, 0.12])

    def fun(x):
        e = anchor_error(x, landmarks, target, ref.aspect)
        bias = np.r_[(x[:6] - prior) / anchor_scale, (x[6:] - 1) / 0.15]
        return np.r_[e.ravel() / 0.025, bias * 2]

    x = least_squares(
        fun,
        np.r_[base, 1.0, 1.0],
        x_scale="jac",
        loss="soft_l1",
        max_nfev=50,
        bounds=(
            np.r_[base[0] - 18.0, max(2.0, base[1] - 18), 0.04, 0.55 * base[3], -0.2, -0.2, 0.78, 0.84],
            np.r_[base[0] + 18.0, min(87.0, base[1] + 18), 1.5, 1.5 * base[3], 1.2, 1.2, 1.22, 1.16],
        ),
    ).x
    return x
