"""Fit editable placements using visible mesh evidence, never a reference decal.

Forward and reverse contour matches use tangents at two scales. Each step
linearizes screen displacement w.r.t. local translation, scale and attitude.
A separate camera update is constrained by both locked structure and internal
feature boxes. This is a proposal only. True contact and motion are verified
on a complete reassembly before publishing a single edit.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ...solid_bake import _bary
from . import reference_fit as rf
from .assemble import _placement_pivot


def _outline(mask, w):
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    points = []
    features = []
    for path in contours:
        if len(path) < 5:
            continue
        p = path[:, 0].astype(float) + 0.5
        if cv2.contourArea(path, oriented=True) > 0:
            p = p[::-1]
        normals = []
        for radius in (3.0, 12.0):
            sigma = min(len(p) / 8, max(1.5, w * radius / 512))
            tangent = ndimage.gaussian_filter1d(p, sigma, axis=0, order=1, mode="wrap")
            normals.append(tangent[:, ::-1] * [-1, 1])
        points.append(p)
        features.append(np.column_stack(normals))
    if not points:
        raise ValueError("no traceable boundary")
    return np.vstack(points), np.vstack(features)


def _align(src, dst, w, ratio):
    a, n = src
    b, m = dst
    strength = w * ratio * np.array([0.5, 0.5, 1.0, 1.0])
    fa = np.column_stack((a, n * strength))
    fb = np.column_stack((b, m * strength))
    d1, g = cKDTree(fb).query(fa)
    d2, f = cKDTree(fa).query(fb)
    return np.r_[np.arange(len(a)), f], np.r_[g, np.arange(len(b))], np.r_[d1, d2]


def _matrices(z, centres, angles, spans):
    """Affine transform of each rigid placement about its original centre."""
    rot = Rotation.from_euler("YXZ", angles + z[:, 6:]).as_matrix()
    initial = Rotation.from_euler("YXZ", angles).as_matrix()
    linear = (rot * np.exp(z[:, None, 3:6])) @ initial.transpose(0, 2, 1)
    offset = centres + z[:, :3] * spans - np.einsum("bij,bj->bi", linear, centres)
    return np.concatenate([linear, offset[..., None]], axis=2)


def _apply(points, xforms):
    return np.einsum("bij,bj->bi", xforms[:, :, :3], points) + xforms[:, :, 3]


class SceneFit:
    def __init__(self, geo, parts, target, x, ref):
        self.target = np.array(target, dtype=float)
        self.ref = ref
        self.x = x
        self.geo = geo
        self.boundary = _outline(ref.mask, ref.size[0])
        poses = {p["id"]: p for c in parts.values() for p in c["placements"]}
        rows = [poses[n] for n in geo.owners]
        self.centres = np.array([p["centerYUp"] for p in rows], float)
        self.dim = np.array([p["sizeYUp"] for p in rows], float)
        self.spans = self.dim.max(1, keepdims=True)
        self.angles = np.radians(
            [[p.get(key) or 0.0 for key in ("rotationYDeg", "rotationXDeg", "rotationZDeg")] for p in rows]
        )
        self.ground = self.centres[:, 1] - self.dim[:, 1] * 0.5 < self.spans[:, 0] * 0.05
        if len(rows) != len(poses) or len(poses) != len(set(geo.owners)):
            raise ValueError("placement IDs are not one-to-one")
        self.owners = np.repeat(geo.nodes, 3)
        self.xyz = geo.triangles.reshape(-1, 3)
        self.slices = [np.flatnonzero(self.owners == i) for i in range(len(rows))]
        self.limit = np.zeros((len(rows), 9))

    def bind(self, parts, report):
        from ...assembly_constraints import mounted_planes

        places = {p["id"]: p for c in parts.values() for p in c["placements"]}
        members = {p["id"]: c for c in parts.values() for p in c["placements"]}
        self.instance = np.array([places[k]["centerYUp"] for k in self.geo.owners])
        n = len(self.geo.owners)
        self.radius = self.dim.max(axis=1)
        self.lam = np.tile(np.array([1.55, 1.55, 1.55, 0.54, 0.66, 0.54, 0.50, 1.0, 1.0]), (n, 1))
        self.anchor = np.zeros((n, 4))
        self.slack = np.zeros((n, 4))
        self.hulls = []
        self.out = np.zeros((n, 3))
        self.foot = np.zeros(n, bool)
        links = {k: set() for k in places}
        for row in report["interfaceChecks"]:
            if row["contactRequired"]:
                a, b = row["nodes"]
                links[a].add(b)
                links[b].add(a)
        joints = {r["name"]: r for r in report["joints"]["joints"]}
        hosts = {r["parent"] for r in joints.values()}
        degree = {k: 0 for k in places}
        seats = {k: set() for k in places}
        for a, b in report.get("seats", []):
            degree[a] += 1
            degree[b] += 1
            seats[a].add(b)
            seats[b].add(a)
        for i, name in enumerate(self.geo.owners):
            pts = self.geo.support(i)
            self.hulls.append(pts)
            p = places[name]
            if p.get("imageBox"):
                self.anchor[i] = (
                    np.array(p["imageBox"]) * [1, self.ref.aspect, 1, self.ref.aspect] * self.ref.size[0]
                )
                self.slack[i] = 1
            if name in hosts or (report.get("seats") and (degree[name] >= 4 or name in joints)):
                continue
            size = self.dim[i]
            if name in joints:
                j = joints[name]
                if j["type"] == "hinge":
                    self.centres[i] = j["origin"]
                    axis = np.abs(np.array(j["axis"]) @ Rotation.from_euler("YXZ", self.angles[i]).as_matrix())
                    self.limit[i, 3:6] = 0.16
                    if axis.max() > 0.99999 and not np.any(self.angles[i, 1:]):
                        self.limit[i, 6 + int(np.argmax(axis[[1, 0, 2]]))] = 0.35
                    self.lam[i, 6:] = 0.36
                continue
            member = members[name]
            # A declared seat is directional. A screen-space edge cannot tell
            # us that a fixed mount swivelled or that one copy of a rigid
            # prototype was stretched. Keep their authored relative frames.
            if member.get("mountOn") and (p.get("spanSeat") or not links[name]):
                continue
            if len(links[name]) >= 2:
                if self.ground[i] and len(links[name]) >= 3:
                    self.limit[i, 3:6] = [0.055, 0, 0.055]
                continue
            # A repeated insert can sit anywhere along its supporting surface.
            # Only refine a measured, unarticulated, single-ended placement.
            # Other copies, rigid joints and through-spans keep their own frames.
            if (
                not links[name]
                and len(seats[name]) in (1, 2)
                and not member.get("joint")
                and not member.get("mountOn")
                and not p.get("pivotYUp")
                and not p.get("spanSeat")
                and p.get("imageBox")
                and len(member["placements"]) > 1
                and size[1] > 1.55 * max(size[0], size[2])
                and any(members[n].get("id") in (member.get("embedIn") or []) for n in seats[name])
            ):
                low = pts[:, 1].min()
                near = pts[pts[:, 1] - low <= 0.085 * size[1]]
                self.centres[i] = np.median(near, axis=0)
                self.foot[i] = True
                # Allow less than one foot-width of lateral motion. The base
                # elevation, measured cant and polarity of a leaning form survive.
                travel = min(0.16, 0.8 * min(size[0], size[2]) / self.radius[i])
                self.limit[i] = [travel, 0, travel, 0.35, 0.4, 0.35, 0.30, 0.19, 0.19]
                self.limit[i, 7:] = np.minimum(0.19, np.abs(self.angles[i, 1:]) * 0.89 + 0.035)
                self.lam[i] = [0.45, 3.0, 0.45, 0.26, 0.32, 0.26, 0.25, 0.29, 0.29]
                rel = self.centres[i] - self.target
                rel[1] = 0
                self.out[i] = rel / max(np.linalg.norm(rel), 0.0001)
                continue
            if np.any(self.angles[i, 1:]):
                # A leaning, single-ended form may still refine its profile.
                # Anchor at the actual low end instead of rotating its centre.
                # Keep explicit cant, footing, and the sense of the tilt.
                if not links[name] and size[1] > 0.7 * self.radius[i]:
                    low = pts[:, 1].min()
                    near = pts[pts[:, 1] - low <= 0.085 * size[1]]
                    self.centres[i] = np.median(near, axis=0)
                    self.foot[i] = True
                    self.limit[i] = [0.025, 0, 0.025, 0.16, 0.18, 0.16, 0.10, 0.10, 0.10]
                    if p.get("imageBox"):
                        # The root is measured and fixed. Allow additional
                        # reach if a visible end falls short in projection.
                        self.limit[i, 4] = 0.38
                    self.limit[i, 7:] = np.minimum(self.limit[i, 7:], np.abs(self.angles[i, 1:]) * 0.65 + 0.015)
                    self.lam[i] = [2.0, 3.0, 2.0, 0.52, 0.45, 0.52, 0.64, 0.58, 0.58]
                continue
            # Preserve the footprint of a repeated form embedded at its base.
            if self.ground[i] and not links[name]:
                fixed = self.centres[i].copy()
                fixed[1] = np.min(pts[:, 1])
                self.centres[i] = fixed
                self.foot[i] = True
                travel = min(0.11, 0.24 * min(size[0], size[2]) / self.radius[i])
                self.limit[i] = [travel, 0, travel, 0.31, 0.37, 0.31, 0.44, 0.46, 0.46]
                self.lam[i] = [1.7, 3.0, 1.7, 0.52, 0.36, 0.52, 0.28, 0.32, 0.32]
                rel = fixed - self.target
                rel[1] = 0
                self.out[i] = rel / max(np.linalg.norm(rel), 0.0001)
                continue
            if not links[name]:
                low = pts[:, 1].min()
                near = pts[pts[:, 1] - low < size[1] * 0.10]
                self.centres[i] = np.median(near, axis=0)
                self.limit[i] = [0.15, 0.03, 0.15, 0.25, 0.25, 0.25, 0.39, 0.3, 0.35]
                self.lam[i] = [1.0, 2.0, 1.0, 0.44, 0.44, 0.44, 0.32, 0.35, 0.34]
                continue
            other = places[next(iter(links[name]))]
            r = Rotation.from_euler("YXZ", self.angles[i]).as_matrix()
            d = np.subtract(other["centerYUp"], self.centres[i]) @ r
            dim = np.argmax(np.maximum(np.abs(d) - np.array(other["sizeYUp"]) * 0.5, 0) / size)
            if abs(d[dim]) < 0.4 * size[dim]:
                dim = np.argmax(abs(d))
            side = r[:, dim] * np.sign(d[dim])
            height = (pts - self.centres[i]) @ side
            self.centres[i] = np.median(pts[height >= height.max() - 0.1 * size[dim]], axis=0)
            self.limit[i, :3] = 0.105
            self.limit[i, np.argmax(abs(side))] = 0.0
            shared = member.get("mountOn") and any(
                peer["id"] != name and np.allclose(peer["sizeYUp"], size, rtol=1.e-5)
                for peer in member["placements"]
            )
            if not shared:
                self.limit[i, 3:6] = 0.17
            if not member.get("mountOn"):
                self.limit[i, 6:] = 0.141
                self.lam[i, 6:] = 0.77

        planes = mounted_planes(parts)
        self.registered = np.zeros((n, 3), dtype=bool)
        for i, name in enumerate(self.geo.owners):
            self.registered[i, list(planes.get(name, ()))] = True
        self.limit[:, :3][self.registered] = 0.
        from ... import assembly_alignment
        protected = assembly_alignment.participants(assembly_alignment.rules(parts))
        self.fixed = np.asarray([name in protected for name in self.geo.owners], dtype=bool)
        self.limit[self.fixed] = 0.

    def registered_pose(self, z):
        """Scaling about a contact pivot can move the instance centre even with zero translation."""
        if self.fixed.any():
            z = z.copy()
            z[self.fixed] = 0.
        if not self.registered.any():
            return z
        moved = _apply(self.instance, _matrices(z, self.centres, self.angles, self.spans))
        corrected = z.copy()
        corrected[:, :3] += np.where(self.registered, (self.instance - moved) / self.spans, 0.)
        corrected[self.fixed] = 0.
        return corrected

    def transformed(self, z):
        mat = _matrices(z, self.centres, self.angles, self.spans)
        points = np.empty_like(self.xyz)
        for i, idx in enumerate(self.slices):
            points[idx] = self.xyz[idx] @ mat[i, :, :3].T + mat[i, :, 3]
        return rf.Triangles(points.reshape(-1, 3, 3), self.geo.nodes, self.geo.owners, self.geo.slots)

    def derivative(self, pts, idx, z):
        values = []
        for d in np.vstack((np.zeros((1, 9)), np.eye(9) * 0.0001)):
            mats = _matrices(z + d, self.centres, self.angles, self.spans)
            world = _apply(pts, mats[idx])
            uv = rf.project(world, self.target, self.x, self.ref.aspect) * self.ref.size[0]
            values.append(uv)
        return values[0], (np.stack(values[1:], axis=2) - values[0][..., None]) * 1.0e4

    def pose_refine(self, xyz, idx, dest, wgt):
        w = self.ref.size[0]
        x = self.x.copy()
        fixed = ~self.limit.any(1)
        if not hasattr(self, "initial"):
            self.initial = x.copy()
            self.aim = np.vstack(self.hulls)
            self.starts = np.cumsum([0] + list(map(len, self.hulls)))[:-1]
            self.footprints = self.anchor.copy()
        solid = fixed[idx]
        reg = 0.18 + solid * 0.84
        boxreg = (1.7 * self.slack) * (0.6 + fixed[:, None])

        def fun(q):
            pos = rf.project(xyz, self.target, q, self.ref.aspect) * w
            e = pos - dest
            projected = rf.project(self.aim, self.target, q, self.ref.aspect) * w
            rb = np.column_stack(
                (
                    np.minimum.reduceat(projected, self.starts, axis=0),
                    np.maximum.reduceat(projected, self.starts, axis=0),
                )
            )
            ae = rb - self.footprints
            ae = ae * boxreg / np.sqrt(1 + np.square(ae / (w * 0.029)))
            bias = (q - self.initial) / np.array([3.0, 5.0, 0.22, self.initial[3] * 0.05, 0.04, 0.035])
            band = (q - x) / np.array([0.9, 1.0, 0.07, x[3] * 0.025, 0.009, 0.01])
            return np.r_[(e * wgt[:, None] * reg[:, None]).ravel(), ae.ravel(), bias * w * 0.04, band * w * 0.019]

        border = np.array([4, 5, min(0.25, self.initial[2] * 0.55), self.initial[3] * 0.07, 0.03, 0.04])
        self.x = least_squares(
            fun, x, x_scale="jac", bounds=(self.initial - border, self.initial + border), max_nfev=4
        ).x

    def refine(self, scene, z, ids, hit, step, *, fixed_camera=False):
        w, _h = self.ref.size
        src = _outline(ids >= 0, w)
        a, b, dist = _align(src, self.boundary, w, max(0.004, 0.027 * (0.89**step)))
        u, v = src[0][a].astype(int).T
        sel = v * w + u
        faces = hit["primID"][sel]
        weights = _bary(hit, sel)
        orig = rf._mix(self.geo.triangles[faces], weights)
        idx = self.geo.nodes[faces]
        strength = np.sqrt(1 / (1 + (dist / (w * max(0.02, 0.076 * 0.86**step))) ** 2))
        if not fixed_camera and step % 2 == 0:
            self.pose_refine(scene.points(hit, sel), idx, self.boundary[0][b], strength)
        pixels, J = self.derivative(orig, idx, z)
        delta = self.boundary[0][b] - pixels
        out = z.copy()
        # Anchor each silhouette to its declared image footprint with low confidence on invisible sides.
        xforms = _matrices(z, self.centres, self.angles, self.spans)
        hulls = np.vstack(self.hulls)
        idx_h = np.repeat(np.arange(len(self.hulls)), [len(h) for h in self.hulls])
        hp = rf.project(_apply(hulls, xforms[idx_h]), self.target, self.x, self.ref.aspect) * w
        ix = np.zeros((len(z), 4), int)
        start = 0
        for k, hull in enumerate(self.hulls):
            p = hp[start : start + len(hull)]
            ix[k] = np.r_[p.argmin(0), p.argmax(0)] + start
            start += len(hull)
        bound_ids = ix.ravel()
        proj, db = self.derivative(hulls[bound_ids], idx_h[bound_ids], z)
        p = proj[np.arange(len(proj)), np.arange(len(proj)) % 2].reshape(-1, 4)
        j = db[np.arange(len(proj)), np.arange(len(proj)) % 2].reshape(-1, 4, 9)
        # A foreground feature can be wholly inside the main silhouette.
        # Its declared footprint still constrains the *visible* ends. Never
        # shrink a hidden end to the bounding box of a visible fragment.
        evidence = rf.visible_extents(self.geo.nodes, ids, p, self.anchor, self.slack)
        for k in np.flatnonzero(np.bincount(idx, minlength=len(z)) + evidence.any(1)):
            m = idx == k
            if not self.limit[k].any() or (m.sum() < 5 and not evidence[k].any()):
                continue
            weight = strength[m, None]
            radius = self.spans[k, 0] * w * self.x[3]
            # An occluded margin is unreliable. Fit observed extremes first.
            err = self.anchor[k] - p[k]
            bweight = (max(1.15, 4.5 * 0.86**step) * self.slack[k]) * np.sqrt(
                1 / (1 + np.square(err / (w * 0.051)))
            )
            if m.sum() < 5:
                bweight[:] = 0
            bweight = np.maximum(bweight, evidence[k] * 2.75)
            d = np.r_[(delta[m] * weight).ravel(), err * bweight]
            M = np.vstack(((J[m] * weight[:, :, None]).reshape(-1, 9), j[k] * bweight[:, None]))
            A = np.diag(radius * self.lam[k])
            rhs = M.T @ d - A.T @ (A @ z[k])
            mat = M.T @ M + A.T @ A + np.eye(9) * (radius * 0.33) ** 2
            # Active-set box solver: recalculate free variables when clipping a step.
            dz = np.zeros(9)
            limit = self.limit[k]
            low = np.maximum(-0.1, -limit - z[k])
            high = np.minimum(0.1, limit - z[k])
            if self.foot[k] and limit[4] > 0.18 and np.any(self.angles[k, 1:]):
                low[4] = max(low[4], -0.18 - z[k, 4])
                if not evidence[k, 1]:
                    high[4] = min(high[4], max(0, 0.18 - z[k, 4]))
            active = limit > 0
            for _ in range(9):
                if not active.any():
                    break
                dz[active] = np.linalg.solve(
                    mat[active, :][:, active], rhs[active] - mat[active, :][:, ~active] @ dz[~active]
                )
                legal = (dz >= low) & (dz <= high)
                if legal[active].all():
                    break
                dz = np.clip(dz, low, high)
                active &= legal
            out[k] = z[k] + dz * 0.85
            if self.foot[k]:
                diff = self.out[k]
                q = self.centres[k]
                matrix = _matrices(out[k : k + 1], q[None, :], self.angles[k : k + 1], self.spans[k : k + 1])[0]
                tip = self.instance[k] + [0, 0.36 * self.dim[k, 1], 0]
                shift = (matrix[:, :3] @ tip + matrix[:, 3] - tip) / self.spans[k, 0]
                # Without signed distance evidence don't lean through the region behind a rooted member.
                if self.dim[k, 1] > 0.7 * self.spans[k, 0]:
                    out[k, :3] += diff * max(0.0, -(shift @ diff) - 0.024)
                out[k, :3] += diff * max(0.0, -(out[k, :3] @ diff) - 0.029)
        return np.clip(out, -self.limit, self.limit)

    def _rest_on_ground(self, z):
        # Limit tilted embedded roots to their original ground plane.
        mat = _matrices(z, self.centres, self.angles, self.spans)
        result = z.copy()
        for i in np.flatnonzero(self.foot):
            pts = self.hulls[i]
            y = (pts @ mat[i, 1, :3]).min() + mat[i, 1, 3]
            result[i, 1] += (pts[:, 1].min() - y) / self.spans[i, 0]
        return result

    def solve(self, check, *, count=26, seconds=13.0, fixed_camera=False):
        start = time.monotonic()
        z = np.zeros_like(self.limit)
        best = float("inf")
        candidate = self.x.copy()
        accepted = z.copy()
        stale = 0
        moving = rf.MovingView(self.geo, self.hulls) if len(self.geo.triangles) > 100_000 else None
        self.moving = moving
        for step in range(count):
            check()
            if moving is not None:
                scene = moving.pose(_matrices(z, self.centres, self.angles, self.spans))
            else:
                scene = self.geo if step == 0 else self.transformed(z)
            ids, hit = scene.trace(self.target, self.x, self.ref.size)
            loss, _ = self.ref.match(ids)
            if loss < best:
                stale = 0 if loss < best - 0.018 else stale + 1
                best = loss
                accepted = z.copy()
                candidate = self.x.copy()
            else:
                stale += 1
            if stale >= 5 or time.monotonic() - start >= seconds:
                break
            z = self.registered_pose(self.refine(scene, z, ids, hit, step, fixed_camera=fixed_camera))
        return self._rest_on_ground(accepted), candidate, step + 1

    def updates(self, z, components):
        """Return the full placement set with both stored and inferred pivots transformed."""
        placements = {p["id"]: p for c in components.values() for p in c["placements"]}
        centres = np.array([placements[k]["centerYUp"] for k in self.geo.owners])
        mats = _matrices(z, self.centres, self.angles, self.spans)
        centre2 = _apply(centres, mats)
        changed = {}
        for cid, c in components.items():
            rows = []
            for p in c["placements"]:
                i = self.geo.owners.index(p["id"])
                if not np.any(z[i]):
                    rows.append(dict(p))
                    continue
                angles = self.angles[i] + z[i, 6:]
                row = {
                    **p,
                    "centerYUp": centre2[i].tolist(),
                    "sizeYUp": (self.dim[i] * np.exp(z[i, 3:6])).tolist(),
                    **{
                        key: float(np.degrees(angle))
                        for key, angle in zip(("rotationYDeg", "rotationXDeg", "rotationZDeg"), angles)
                    },
                }
                pivot = _placement_pivot(c, p)
                if pivot is not None:
                    row["pivotYUp"] = (mats[i, :, :3] @ pivot + mats[i, :, 3]).tolist()
                rows.append(row)
            changed[cid] = {**c, "placements": rows}
            if (c.get("joint") or {}).get("origin") is not None and "pivotYUp" in rows[0]:
                changed[cid]["joint"] = {**c["joint"], "origin": rows[0]["pivotYUp"]}
        return changed

    def witness(self, i, j, memo, mats):
        """Closest surface points on the transformed triangle meshes."""
        import fcl

        from ...mesh_clearance import _bvh

        def body(a):
            if a not in memo:
                vertices = self.xyz[self.slices[a]] @ mats[a, :, :3].T
                faces = np.arange(len(vertices)).reshape(-1, 3)
                memo[a] = _bvh(vertices, faces)
            return fcl.CollisionObject(memo[a], fcl.Transform(np.array(mats[a, :, 3])))

        result = fcl.DistanceResult()
        d = fcl.distance(body(i), body(j), fcl.DistanceRequest(enable_nearest_points=True), result)
        if d <= 1.0e-6 or not np.isfinite(d):
            return None
        p, q = np.array(result.nearest_points, float)
        if not np.allclose(np.linalg.norm(q - p), d, atol=2.0e-6):
            return None
        return p, q

    def connect(self, z, components, report):
        """Re-seat a movable support onto its actual neighbour. Never alter joint limits."""
        from ...assembly_constraints import signed_gap

        poses = {p["id"]: p for c in self.updates(z, components).values() for p in c["placements"]}
        joints = {j["name"] for j in report["joints"]["joints"]}
        moving = joints | {j["parent"] for j in report["joints"]["joints"]}
        pairs = []
        chosen = {}
        for row in report["interfaceChecks"]:
            a, b = row["nodes"]
            if a not in poses or b not in poses:
                continue
            if row["contactRequired"] or (
                row.get("plannedBoxGapM") is not None
                and not (a in joints or b in joints)
                and abs(signed_gap(poses[a], poses[b])) <= row["toleranceM"]
            ):
                pairs.append((a, b, row["toleranceM"]))
            if row.get("gapM") is not None and row["gapM"] < row["toleranceM"]:
                for k, rel in [(a, b), (b, a)]:
                    rank = (not row["contactRequired"], row["gapM"], -(row["penetrationPct"] or 0), rel)
                    if rank < chosen.get(k, (True, 1.0e6, 0, "")):
                        chosen[k] = rank
        for k, rank in chosen.items():
            if not any(k in pair[:2] for pair in pairs):
                pairs.append((k, rank[-1], report["contacts"]["toleranceM"]))
        memo = {}
        out = z.copy()
        mats = _matrices(out, self.centres, self.angles, self.spans)
        for a, b, tol in pairs:
            i, j = self.geo.owners.index(a), self.geo.owners.index(b)
            if not z[i].any() and not z[j].any():
                continue
            if (
                not z[i].any()
                or a in moving
                or (
                    b not in moving
                    and z[j].any()
                    and self.limit[j, :3].any()
                    and (not self.limit[i, :3].any() or self.radius[j] < self.radius[i])
                )
            ):
                i, j = j, i
                a, b = b, a
            if not self.limit[i, :3].any() or a in moving:
                continue
            hit = self.witness(i, j, memo, mats)
            if hit is None:
                continue
            p, q = hit
            amount = np.linalg.norm(q - p)
            if amount <= min(0.25 * tol, 0.001 * self.radius[i]):
                continue
            if amount > 0.2 * self.radius[i] or (self.foot[i] and abs(p[1] - q[1]) > 0.035 * self.radius[i]):
                out[i] = 0
                mats[i, :, :3] = np.eye(3)
                mats[i, :, 3] = 0
                memo.pop(i, None)
                continue
            delta = q - p
            out[i, :3] += delta / self.radius[i]
            mats[i, :, 3] += delta
        return out


def _padding(ref, x):
    """Overscan so film clipping cannot hide an out-of-frame component."""
    dims = np.array(ref.size)
    pad = np.maximum(1, np.rint(dims * 0.1).astype(int))
    size = dims + 2 * pad
    ratio = dims[0] / size[0]
    pose = x.copy()
    pose[2] /= ratio
    pose[3] *= ratio
    pose[4:] = (pose[4:] * dims + pad) / size
    border = ((pad[1], pad[1]), (pad[0], pad[0]))
    padded = rf.Reference(np.pad(ref.rgb, (*border, (0, 0))), np.pad(ref.mask, border), int(size[0]))

    def undo(p):
        result = p.copy()
        result[2] *= ratio
        result[3] /= ratio
        result[4:] = (result[4:] * size - pad) / dims
        return result

    return padded, pose, ratio, np.tile(pad, 2), undo


def _vertical(geo, parts, camera, report, factor):
    """Change the massing of a generated concept, keeping rotations and bearings exact."""
    import copy

    if any(p.get("rotationXDeg") or p.get("rotationZDeg") for c in parts.values() for p in c["placements"]) or any(
        j["type"] not in ("fixed", "slide") and 1.0e-5 < abs(j["axis"][1]) < 0.99999
        for j in report["joints"]["joints"]
    ):
        factor = 1.0
    factor = float(factor)
    parts = copy.deepcopy(parts)
    camera = copy.deepcopy(camera)
    report = copy.deepcopy(report)
    if factor != 1.0:
        for c in parts.values():
            for p in c["placements"]:
                for key in ("centerYUp", "sizeYUp", "pivotYUp"):
                    if p.get(key):
                        p[key][1] *= factor
            if (c.get("joint") or {}).get("origin"):
                c["joint"]["origin"][1] *= factor
        for rec in report["joints"]["joints"]:
            if rec.get("origin"):
                rec["origin"][1] *= factor
        camera["target"][1] *= factor
        geo = rf.Triangles(geo.triangles * [1.0, factor, 1.0], geo.nodes, geo.owners, geo.slots)
    return geo, parts, camera, report, factor


def _trial(geo, components, camera, report, ref, lines, check):
    start, factor = rf.estimate_proportions(geo, components, ref, camera, lines)
    source, parts, cam, info, factor = _vertical(geo, components, camera, report, factor)
    baseline = rf.camera_values(camera)
    if not np.allclose(start, baseline):
        # A fit to landmarks can improve box coordinates while degrading
        # the actual mesh, especially when `_vertical` rejects a coupled
        # height change. Compare both hypotheses in the entire film gate.
        def loss(scene, pose, x):
            padded, seed, *_ = _padding(ref, x)
            ids, _ = scene.trace(pose["target"], seed, padded.size)
            return padded.match(ids)[0]

        check()
        if loss(geo, camera, baseline) <= loss(source, cam, start):
            start = baseline
            source, parts, cam, info, factor = _vertical(geo, components, camera, report, 1.0)
    padded, x, ratio, shift, undo = _padding(ref, start)
    matcher = SceneFit(source, parts, cam["target"], x, padded)
    matcher.bind(parts, info)
    matcher.anchor = matcher.anchor * ratio + shift
    z, pose, steps = matcher.solve(check)
    check()
    z = matcher.registered_pose(matcher.connect(z, parts, info))
    return matcher, parts, z, rf.as_camera(cam, undo(pose)), factor, steps


def _metrics(geo, cam, ref):
    """Measure the entire projection in the original frame, including unseen sides."""
    from ... import fidelity

    x = rf.camera_values(cam)
    limits = geo.projected_bounds(cam["target"], x, ref.aspect)
    clipped = max(0.0, float(np.max(np.r_[-limits[0], limits[1] - [1.0, ref.aspect]])))
    ids, _ = geo.trace(cam["target"], x, ref.size)
    loss, iou = ref.match(ids)
    geo_report = fidelity.score_geometry_masks(ref.mask, ids >= 0, view="iso", same_frame=True)
    return {
        "error": round(loss, 4),
        "iou": round(iou, 5),
        "silhouette": geo_report["score"],
        "boundaryF": geo_report["boundaryF"],
        "clipped": round(clipped, 6),
    }


def _improved(before, after):
    return (
        after["error"] < before["error"] * 0.98
        and after["silhouette"] >= before["silhouette"] + 0.4
        and after["iou"] >= before["iou"]
        and after["boundaryF"] >= before["boundaryF"]
        and after["clipped"] <= before["clipped"]
    )


def _contain(fit, z, cam, ref):
    """Keep every projected extreme inside the image, including thin parts.

    Rejecting one of the proposed part transforms can expose a previously
    hidden extremity. Move the principal point only as much as necessary
    and widen the lens if translation alone cannot contain the model.
    """
    x = rf.camera_values(cam)
    mats = _matrices(z, fit.centres, fit.angles, fit.spans)
    pos = np.vstack([p @ m[:, :3].T + m[:, 3] for p, m in zip(fit.hulls, mats, strict=True)])
    pixels = rf.project(pos, np.asarray(cam["target"]), x, ref.aspect)
    frame = np.array([1.0, ref.aspect])
    lo, hi = pixels.min(0), pixels.max(0)
    margin = 2.0 / ref.size[0]
    zoom = min(1.0, float(np.min((frame - 2 * margin) / np.maximum(hi - lo, 1.0e-8))))
    if zoom < 0.9:
        return cam
    principal = x[4:] * frame
    centre = principal * (1.0 - zoom)
    delta = np.clip(centre, margin - lo * zoom, frame - margin - hi * zoom)
    x[4:] = (principal * zoom + delta) / frame
    x[2] /= zoom
    x[3] *= zoom
    return rf.as_camera(cam, x)


def _refit_frame(fit, z, posed, camera, ref, before, check):
    """Recheck the final feasible object, including every off-screen extremity."""
    best = _metrics(posed, camera, ref)
    valid = _improved(before, best)
    if valid and best["silhouette"] >= before["silhouette"] + 4.0:
        return camera, best
    mats = _matrices(z, fit.centres, fit.angles, fit.spans)
    support = np.vstack([p @ m[:, :3].T + m[:, 3] for p, m in zip(fit.hulls, mats, strict=True)])
    options = rf.frame_candidates(posed, camera["target"], rf.camera_values(camera), support, ref, check)
    for pose in options[:2]:
        candidate = rf.as_camera(camera, pose)
        report = _metrics(posed, candidate, ref)
        if _improved(before, report) and (
            not valid or (report["silhouette"] > best["silhouette"] and report["error"] <= best["error"])
        ):
            valid = True
            camera, best = candidate, report
    return camera, best


def _fit_world(components, camera, geo, length):
    """Uniform scale, preserving declared travel in metres and all hinge arcs."""
    xyz = geo.triangles.reshape(-1, 3)
    return _fit_bounds(components, camera, xyz.min(axis=0), xyz.max(axis=0), length)


def _world_origin(lower, upper):
    centre = (upper + lower) * 0.5
    centre[1] = lower[1]
    return centre


def _fit_bounds(components, camera, lower, upper, length):
    """Apply the same change of coordinates to geometry, pivots and every camera hypothesis."""
    centre = _world_origin(lower, upper)
    ratio = float(length) / max(1.0e-8, float(max(upper - lower)))
    return transformed(components, camera, centre, ratio), ratio


def transformed(components, camera, centre, ratio):
    """Replay a recorded assembly frame on the exact original placements, joints and camera."""
    centre = np.asarray(centre, dtype=float)
    if centre.shape != (3,) or not np.isfinite(centre).all():
        raise ValueError("invalid assembly origin")
    if not 0.55 <= ratio <= 1.8:
        raise ValueError("unreliable assembly extent")

    def point(pos):
        return ((np.asarray(pos) - centre) * ratio).tolist()

    for c in components.values():
        for p in c["placements"]:
            p["centerYUp"] = point(p["centerYUp"])
            p["sizeYUp"] = (np.asarray(p["sizeYUp"]) * ratio).tolist()
            if p.get("pivotYUp"):
                p["pivotYUp"] = point(p["pivotYUp"])
        if (c.get("joint") or {}).get("origin"):
            c["joint"] = {**c["joint"], "origin": point(c["joint"]["origin"])}

    def pose_after_fit(candidate):
        updated = dict(candidate)
        if candidate.get("target") is not None:
            updated["target"] = point(candidate["target"])
        if candidate.get("image") and candidate.get("distance"):
            pose = rf.camera_values(candidate)
            pose[3] /= ratio
            updated = rf.as_camera(updated, pose)
        elif candidate.get("distance"):
            updated["distance"] = candidate["distance"] * ratio
        return updated

    updated = pose_after_fit(camera)
    if camera.get("candidates"):
        updated["candidates"] = [pose_after_fit(c) for c in camera["candidates"]]
    return updated


def _resolve_camera(geo, components, cam, ref, lines, check):
    """Use the actual surfaces to break a blockout tie, never a mirrored view.

    Box overlap alone can mistake focal length for object height. Require
    measurements that agree on framing, projected member bounds and angle.
    No contribution to the score itself, or changes to the reference mask.
    """
    options = cam.get("candidates") or []
    if (
        not lines
        or not 2 <= len(options) <= 4
        or not all(
            c.get("image") and c.get("target") and c.get("distance", 0) > 0 and not c.get("roll") for c in options
        )
    ):
        return None

    def angular_gap(a, b):
        return abs((a - b + 180.0) % 360.0 - 180.0)

    if any(angular_gap(row["azimuthDeg"], cam["azimuthDeg"]) > 16 for row in options):
        return None
    landmarks = rf.anchors(geo, components, ref)
    if landmarks is None or len(landmarks[1]) < 8:
        return None
    votes = []
    for i, c in enumerate(options):
        check()
        x = rf.camera_values(c)
        prior = rf._pose_prior(x, lines)
        deviation = np.abs(rf.anchor_error(np.r_[x, 1.0, 1.0], landmarks, np.array(c["target"]), ref.aspect))
        measured = _metrics(geo, c, ref)
        votes.append(
            {
                **measured,
                "index": i,
                "anchor": float(np.minimum(deviation, 0.08).mean()),
                "angle": float(np.linalg.norm(x[:2] - prior[:2])),
            }
        )
    votes.sort(key=lambda v: v["error"])
    best = votes[0]
    if best["clipped"] or best["angle"] > 8 or best["anchor"] > 0.05:
        return None
    for other in votes[1:]:
        if (
            best["iou"] < other["iou"] + 0.006
            or best["error"] > other["error"] * 0.97
            or best["anchor"] > other["anchor"] * 0.97
            or best["angle"] > other["angle"] - 2.0
            or (
                other["clipped"] < 1.0 / ref.size[0]
                and (best["silhouette"] < other["silhouette"] or best["boundaryF"] < other["boundaryF"] - 2.0)
            )
        ):
            return None
    return {**cam, **options[best["index"]], "ambiguous": False, "meshCameraEvidence": votes}


def _local_mounts(parts, report, verdict):
    """A component-level finding cannot disambiguate copies or specify a joint edit."""
    targets = {row["componentId"] for row in verdict.get("issues", ()) if row["from"] == "placement"}
    targets.difference_update(verdict.get("missing", ()))
    hosts = {key for obj in parts.values() for key in (obj.get("mountOn") or ())}
    targets.difference_update(hosts)
    result = {}
    for cid in parts.keys() & targets:
        member = parts[cid]
        mounts = member.get("mountOn") or []
        if member.get("joint") or len(member["placements"]) != 1 or len(mounts) != 1:
            continue
        p, = member["placements"]
        base = parts.get(mounts[0])
        if (not base or base.get("joint") or len(base["placements"]) != 1 or p.get("spanSeat")
                or p.get("pivotYUp") is not None):
            continue
        neighbours = {node for row in report["interfaceChecks"] if row["contactRequired"]
                      and p["id"] in row["nodes"] for node in row["nodes"] if node != p["id"]}
        if neighbours == {base["placements"][0]["id"]}:
            result[p["id"]] = cid
    return result


def local_placement(state, verdict, ctx):
    """Refit only explicitly disputed rigid instances, in the reviewed camera and world frame."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from ... import assembly_interfaces, component_assembly
    from . import assemble, assembly_review, outline_review
    from .state import CONCEPT_INPUTS

    report, cam = state.get("interfaces") or {}, state.get("camera") or {}
    if (not report.get("ok") or report.get("clearanceStatus") != "ready" or not state.get("targetLength")
            or state.get("inputKind") not in CONCEPT_INPUTS or state.get("masterOnly") or state.get("personRound")
            or not cam.get("image") or not cam.get("target") or cam.get("ambiguous") or cam.get("roll")
            or assemble.run_edits(ctx)):
        return {}
    parts = assemble._active(state)
    mounts = _local_mounts(parts, report, verdict)
    if not mounts:
        return {}
    if not assembly_review.still_current(state, verdict.get("evidence") or {}):
        raise assemble._review_changed()
    ctx.check_cancelled()
    ref = rf.Reference.load(outline_review.measured_reference(state), 512)
    geo = rf.Triangles.load(Path(state["assembly"]["glbPath"]))
    fit = SceneFit(geo, parts, cam["target"], rf.camera_values(cam), ref)
    fit.bind(parts, report)
    for i, name in enumerate(geo.owners):
        if name not in mounts or fit.fixed[i]:
            fit.limit[i] = 0.
            continue
        # Preserve the cross section on previously registered world planes.
        axes = Rotation.from_euler("YXZ", fit.angles[i]).as_matrix()
        fit.limit[i, 3:6][np.any(abs(axes[fit.registered[i]]) > 1.e-8, axis=0)] = 0.
        fit.limit[i, 6:] = 0.
    if not fit.limit.any():
        return {}
    before = _metrics(geo, cam, ref)
    z, _, steps = fit.solve(ctx.check_cancelled, fixed_camera=True)
    edits = []
    for member in fit.updates(z, parts).values():
        for p in member["placements"]:
            if p["id"] in mounts and z[geo.owners.index(p["id"])].any():
                edits.append({k: p[k] for k in ("id", "centerYUp", "sizeYUp")})
    if not edits or not _improved(before, _metrics(fit.transformed(z), cam, ref)):
        return {}
    moves = assemble._placement_updates(state, verdict, edits)
    if not moves or not assembly_review.safe_moves(state, moves):
        return {}
    variant = {**state, "components": {**parts, **moves}}
    items, owners, missing = assemble.assembly_items(variant)
    if missing:
        return {}
    with TemporaryDirectory() as root:
        dst = Path(root) / "verified.glb"
        ctx.check_cancelled()
        component_assembly.assemble_components(items, dst)
        checked = assembly_interfaces.check_assembly_interfaces(dst, assemble.interface_manifest(variant), owners)
        if not checked["ok"] or checked["clearanceStatus"] != "ready":
            return {}
        after = _metrics(rf.Triangles.load(dst), cam, ref)
    ctx.check_cancelled()
    if not _improved(before, after):
        return {}
    return {"placementUpdates": moves, "localFit": {"before": before, "after": after, "steps": steps}}


def propose(state, report, ctx, *, translations=None):
    from pathlib import Path

    from PIL import Image

    from ... import assembly_interfaces, component_assembly
    from . import assemble, camera_lines, outline_review, plan

    path = outline_review.measured_reference(state)
    cam = state.get("camera") or {}
    if (
        not path.is_file()
        or not cam.get("image")
        or (cam.get("ambiguous") and not cam.get("candidates"))
        or cam.get("roll")
        or not cam.get("target")
        or (not report["ok"] and not translations)
        or report.get("clearanceStatus") != "ready"
    ):
        return {}
    components = assemble._active(state)
    if sum(len(c["placements"]) for c in components.values()) < 2:
        return {}
    ctx.check_cancelled()
    ref = rf.Reference.load(path, 512)
    lines = (state.get("modulePlan") or {}).get("cameraPrior")
    if not lines:
        with Image.open(path) as src:
            lines = camera_lines.camera_prior(src)
    assembly = state["assembly"]
    geo = rf.Triangles.load(Path(assembly["glbPath"]))
    before = _metrics(geo, cam, ref)
    if translations:
        offsets = np.asarray([translations.get(k, np.zeros(3)) for k in geo.owners], np.float32)
        geo = rf.Triangles(geo.triangles + offsets[geo.nodes, None, :], geo.nodes, geo.owners, geo.slots)
    if cam.get("ambiguous"):
        selected = _resolve_camera(geo, components, cam, ref, lines, ctx.check_cancelled)
        if not selected:
            return {}
        cam = selected
    if before["silhouette"] >= 97.0:
        return {}
    trials = _trial(geo, components, cam, report, ref, lines, ctx.check_cancelled)
    fit, parts, z, candidate, factor, steps = trials
    if translations and factor != 1.0:
        return {}
    refined = []
    if factor == 1.0 and report.get("seats"):
        from . import proposal_guard, region_fit

        groups = region_fit.groups(fit, parts, report)
        baseline = None

        def refine(accepted):
            nonlocal baseline
            baseline = accepted
            fixed = _contain(fit, accepted, candidate, ref)
            return region_fit.propose(fit, accepted, fixed, ref, groups, ctx.check_cancelled)

        z = proposal_guard.constrain(
            Path(assembly["glbPath"]), fit, parts, z, report, ctx.check_cancelled, translations=translations,
            refine=refine if groups else None,
        )
        if baseline is not None and not np.array_equal(z, baseline):
            fixed = _contain(fit, baseline, candidate, ref)
            prior = _metrics(fit.transformed(baseline), fixed, ref)
            test = _metrics(fit.transformed(z), fixed, ref)
            # Colour evidence cannot trade away outline, framing or area.
            if (all(test[key] >= prior[key] for key in ("iou", "boundaryF", "silhouette"))
                    and test["error"] <= prior["error"] and test["clipped"] <= prior["clipped"]):
                refined = [geo.owners[i] for i in np.flatnonzero((z != baseline).any(1))]
            else:
                z = baseline
    fit.moving = None
    work = None
    reset = []
    for attempt in range(2):
        ctx.check_cancelled()
        z = fit.registered_pose(z)
        candidate = _contain(fit, z, candidate, ref)
        posed = fit.transformed(z)
        candidate, measured = _refit_frame(fit, z, posed, candidate, ref, before, ctx.check_cancelled)
        if not _improved(before, measured):
            break
        updates = fit.updates(z, parts)
        plan._check_bounds(list(updates.values()), state["targetLength"])
        if fit.fixed.any():
            # Uniform resizing would change specified metre offsets and absolute locks.
            final_camera, world_scale = candidate, 1.
        else:
            final_camera, world_scale = _fit_world(updates, candidate, posed, state["targetLength"])
        variant = {**state, "components": updates, "camera": final_camera}
        items, owners, missing = assemble.assembly_items(variant)
        if missing:
            break
        if work is None:
            work = ctx.new_dir()
        dst = work / f"registered-{attempt}.glb"
        component_assembly.assemble_components(items, dst)
        ctx.check_cancelled()
        verified = assembly_interfaces.check_assembly_interfaces(
            dst, assemble.interface_manifest(variant), owners
        )
        if verified["ok"] and verified["clearanceStatus"] == "ready":
            if translations:
                from . import placement_fit

                xyz = posed.triangles.reshape(-1, 3)
                origin = _world_origin(xyz.min(0), xyz.max(0))
                if not placement_fit.verified_frame(report, verified, origin, world_scale):
                    break
            after = _metrics(rf.Triangles.load(dst), final_camera, ref)
            if not _improved(before, after):
                break
            ctx.check_cancelled()
            saved = assemble.save_stage(ctx, state, dst, "iface")
            alignment = {
                "before": before,
                "after": after,
                "steps": steps,
                "heightFactor": round(factor, 5),
                "restored": reset,
                "regionAdjusted": [name for name in refined if name not in reset],
            }
            alignment["scale"] = round(world_scale, 6)
            verified.update(alignment=alignment)
            if report.get("corrections"):
                verified["corrections"] = report["corrections"]
            return {
                "components": updates,
                "interfaces": verified,
                "camera": {**final_camera, "meshIoU": after["iou"]},
                "assembly": {**assembly, "assetId": saved["id"], "glbPath": str(dst)},
                "history": [{"node": "iface", "alignment": alignment}],
            }
        if translations or verified["clearanceStatus"] != "ready":
            break
        rejected = {key for row in verified["sendBacks"] for key in row["nodes"]}
        rejected.update(hit["with"] for joint in verified["joints"]["joints"] for hit in joint.get("hits") or [])
        for i, key in enumerate(geo.owners):
            if key in rejected and z[i].any():
                z[i] = 0.0
                reset.append(key)
        if not reset:
            break
    return {}


def normalize_world(state, report, ctx):
    """Apply scale and ground placement even when no visual registration is possible.

    Re-test the declared travel in metres. Never trade a previously valid
    mechanical relationship for a successful dimensional check.
    """
    import copy
    from pathlib import Path

    from ... import assembly_interfaces, component_assembly
    from . import assemble, placement_fit

    if (
        not state.get("targetLength")
        or any(c.get("fitting") for c in (state.get("components") or {}).values())
        or report.get("clearanceStatus") != "ready"
        or not state.get("components")
        or not report.get("joints")
    ):
        return {}
    assembly = state["assembly"]
    if not assembly.get("procedural"):
        return {}
    ctx.check_cancelled()
    # No acceleration structure is needed to find the occupied extent.
    bodies = placement_fit._bodies(Path(assembly["glbPath"]))
    low, high = placement_fit.translated_bounds(bodies, {})
    length = state["targetLength"]
    origin = _world_origin(low, high)
    if max(np.max(abs(origin)), abs(length - max(high - low))) < max(1.0e-5, length * 1.0e-5):
        return {}
    components = copy.deepcopy(assemble._active(state))
    cam = state.get("camera") or {}
    pose, ratio = _fit_bounds(components, cam, low, high, length)
    variant = {**state, "components": components, "camera": pose}
    items, owners, missing = assemble.assembly_items(variant)
    if missing:
        return {}
    check = ctx.check_cancelled
    check()
    dst = ctx.new_dir() / "grounded.glb"
    component_assembly.assemble_components(items, dst)
    check()
    verified = assembly_interfaces.check_assembly_interfaces(
        dst, assemble.interface_manifest(variant), owners
    )
    if (
        verified.get("clearanceStatus") != "ready"
        or (report.get("ok") and not verified["ok"])
        or not placement_fit._faults(verified).issubset(placement_fit._faults(report))
    ):
        return {}
    check()
    saved = assemble.save_stage(ctx, state, dst, "iface")
    transform = {"origin": origin.tolist(), "scale": ratio}
    if report.get("corrections"):
        verified["corrections"] = report["corrections"]
    return {
        "assembly": {**assembly, "assetId": saved["id"], "glbPath": str(dst)},
        "components": components,
        "interfaces": {**verified, "worldTransform": transform},
        **({"camera": pose} if pose else {}),
        "history": [{"node": "iface", "worldTransform": transform}],
    }
