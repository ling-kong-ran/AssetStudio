"""Constrained image-space alignment of a structural plan before detailed modelling.

Keep each placement's local axes, align repeated observations as one camera problem,
and preserve support planes while measuring the change in the *visible* projection.
The input inventory, reference observations and motion graph are immutable.
"""

from __future__ import annotations

from copy import deepcopy
import math
import time

import cv2
import numpy as np
from scipy.linalg import null_space
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ... import assembly_constraints as mounts
from . import blockout as bo
from . import box_visibility


def _region(mask):
    """Only fully enclosed gaps. Do not confuse the open backdrop with a void."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= max(20, mask.size * 0.0008)
    keep[0] = False
    keep[labels[[0, -1], :]] = False
    keep[labels[:, [0, -1]]] = False
    return keep[labels]


def _boundary(mask):
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return np.argwhere(edge)[:, ::-1].astype(float)


def _observations(camera, places, px):
    """Linearise only exposed sides. An occluder cannot describe the width behind it."""
    visible = box_visibility.observe(camera, places, px)
    rows, scores = [], []
    for i, (p, corners) in enumerate(zip(places, px, strict=True)):
        if not p.get("imageBox"):
            continue
        box = np.asarray(p["imageBox"])
        nominal = np.r_[corners.min(0), corners.max(0)]
        seen = visible.get(p["id"], {})
        fraction = seen.get("visibleFraction", 1.)
        span = np.maximum(box[2:] - box[:2], bo.THRESHOLDS["MIN_BOX"])
        weight = np.ones(4)
        if fraction < 1.:
            exposed = seen.get("bounds")
            if exposed is None:
                scores.append((0.65, np.prod(span)**0.5, .65, .55))
                continue
            # The drawing may describe a complete bounding box or its visible
            # portion. Trust their common boundaries, not the clipped boundary.
            loss = np.abs(np.asarray(exposed) - nominal) / np.tile(span, 2)
            weight = np.clip(1. - 3. * loss, 0., 1.)
            weight *= math.sqrt(fraction)
        weight[(box < .004) | (box > .996)] = 0.
        rows.append((i, box, span, weight))
        # Diagnostics use both dimensions of one box, never a mixture of
        # its best sides. A hidden region still incurs an explicit penalty.
        ref = bo._deviation(p["id"], box, nominal)
        if seen.get("bounds"):
            partial = bo._deviation(p["id"], box, seen["bounds"])
            if partial["shift"] < ref["shift"] and abs(math.log(partial["ratio"])) < abs(math.log(ref["ratio"])):
                ref = partial
        shift, scale = ref["shift"], abs(math.log(ref["ratio"]))
        scores.append((min(shift, .60) + .48 * min(scale, .55), np.prod(span)**.5, shift, scale))
    if not scores:
        return rows, (0., 0., 0.)
    residual, area, delta, scale = np.asarray(scores).T
    return rows, (np.average(residual, weights=area), np.median(delta), np.median(scale))


_GAP_AREA = .015     # opening area as a fraction of foreground area
_GAP_OCCUPIED = .65  # projection coverage of the opening


class Observation:
    """Reusable foreground and holes, at the same framing for every proposal."""

    def __init__(self, mask):
        h, w = mask.shape
        self.size = np.maximum(1, np.round(np.array([w, h]) * 384 / max(h, w))).astype(int)
        self.w, self.h = self.size
        self.mask = cv2.resize(mask.astype(np.uint8), tuple(self.size), interpolation=cv2.INTER_NEAREST).astype(bool)
        self.voids = _region(self.mask)
        _, self.labels, self.regions, _ = cv2.connectedComponentsWithStats(self.voids.astype(np.uint8))
        self._indices = self.labels[self.voids] - 1
        self._areas = self.regions[1:, cv2.CC_STAT_AREA]
        self._cutoff = _GAP_AREA * self.mask.sum()
        self._large = self._areas > self._cutoff
        self.target = _boundary(self.mask)
        self.tree = cKDTree(self.target)

    def coverage(self, surface):
        """Do not let one visible opening hide the disappearance of another."""
        if not len(self._indices):
            return {"voidCovered": 0., "worstOpening": 0.}
        inside = surface[self.voids]
        covered = np.bincount(self._indices[inside], minlength=len(self._areas))
        worst = (covered[self._large] / self._areas[self._large]).max(initial=0.)
        return {"voidCovered": float(inside.mean()), "worstOpening": float(worst)}

    def measure(self, camera, places, px=None):
        if px is None:
            px = bo.project_boxes(camera, places)
        sil = bo._silhouette(px * self.size, self)
        edge = _boundary(sil)
        if not len(edge):
            raise ValueError("empty box projection")
        out = self.tree.query(edge)[0]
        inside = cKDTree(edge).query(self.target)[0]
        rows, (residual, shift, scale) = _observations(camera, places, px)
        iou = (sil & self.mask).sum() / (sil | self.mask).sum()
        gaps = self.coverage(sil)
        distance = (out.mean() + inside.mean()) / (2 * max(self.size))
        clipped = np.maximum(-px, px - 1.).max(initial=0.)
        loss = 1. - iou + 1.8 * distance + .46 * residual + .10 * gaps["voidCovered"] + 2.0 * clipped
        values = dict(loss=loss, iou=iou, boundary=distance, landmarks=residual, medianShift=shift,
                      medianLogScale=scale, **gaps, clipping=clipped)
        return {k: round(float(v), 6) for k, v in values.items()}, rows, edge


def better(after, before):
    """Require corroboration from the reference as well as planner annotations."""
    return (after["loss"] < before["loss"] - .001 and after["iou"] >= before["iou"]
            and after["boundary"] <= before["boundary"] + .0003
            and after["landmarks"] <= before["landmarks"] + .0001
            and after["voidCovered"] <= before["voidCovered"]
            and after["worstOpening"] <= before["worstOpening"]
            and after["clipping"] <= before["clipping"] + .0001)


class Rig:
    """Six variables per box: translation in local spans and fractional size change.

    Each oriented gap is linear. A trial may cross the other box's centre,
    so check both directions of each separating axis before accepting it.
    """

    def __init__(self, parts, places, length):
        self.places = places
        self.n = len(places)
        self.width = 6 * (self.n + 1)
        self.centres, self.frames, self.half = (np.asarray(x) for x in zip(*(mounts.frame(p) for p in places)))
        self.span = 2 * self.half.max(1)
        self.arms = self.frames * self.half[:, None, :]
        self.points = self.arms[:, None, :, :] * (2 * bo._BOX[None, :, None, :])
        self.tol = max(length * .00015, .00001)
        self.links = []
        self.shared_scale = []
        self.prior = np.tile([.12, .10, .12, .165, .16, .165], (self.n, 1))
        self.limit = np.tile([.24, .20, .24, .19, .21, .19], (self.n, 1))
        index = {p["id"]: i for i, p in enumerate(places)}
        for name, axes in mounts.mounted_planes(parts).items():
            self.limit[index[name], list(axes)] = 0.
        from ... import assembly_alignment
        spec = assembly_alignment.rules(parts)
        self.protected = assembly_alignment.participants(spec)
        fixed = assembly_alignment.fixed_poses(spec)
        for name in self.protected:
            free = spec[name]["free"] if name not in fixed else ()
            self.limit[index[name], 3:] = 0.
            for axis, coord in enumerate(assembly_alignment.TRANSLATION):
                if coord not in free:
                    self.limit[index[name], axis] = 0.
        self.registration = []
        poses = {p["id"]: p for p in places}
        for source, target, matrix in assembly_alignment.translation_constraints(poses, spec):
            if source in fixed and target in fixed:
                continue
            self.registration.append((index[source], index[target], matrix))
        supports = set()
        prototypes = {}
        for i, p in enumerate(places):
            part = parts[p["componentId"]]
            for owner in part.get("mountOn") or []:
                hosts = parts[owner]["placements"]
                if len(hosts) == 1:
                    supports.add(tuple(sorted((i, index[hosts[0]["id"]]))))
            if part.get("mountOn") and len(part["placements"]) > 1:
                # Preserve authored differences, including intentionally
                # nonuniform copies. Only tie identical local dimensions.
                key = p["componentId"], tuple(p["sizeYUp"])
                first = prototypes.setdefault(key, i)
                if first != i:
                    self.shared_scale.append((first, i))
            if part.get("joint"):
                hosts = mounts.parent_choices(parts, part, p)
                host = min(hosts, key=lambda q: np.linalg.norm(np.subtract(p["centerYUp"], q["centerYUp"])))
                j = index[host["id"]]
                self.limit[[i, j], 3:] = 0.
                self.links.append((i, j))
            if p.get("pivotYUp") is not None or p.get("spanSeat"):
                self.limit[i, 3:] = 0.
            if not p.get("imageBox"):
                self.prior[i] *= .45
        self.links = np.asarray(self.links, int).reshape(-1, 2)
        self.foot = np.flatnonzero(
            (self.centres[:, 1] - np.abs(self.arms[:, 1]).sum(1) <= length * .002)
            | np.array([bool(parts[p["componentId"]].get("embedIn")) for p in places])
        )
        self._constraints()
        # An overlapping pair can be an explicit attachment too. Never
        # select among copies by order or infer a mount from embedIn.
        self.mounted = np.array([(a, b) in supports for a, b in zip(self.i, self.j, strict=True)], bool)
        self.mounted &= self.initial <= self.tol

    def _constraints(self):
        # Broad phase expanded by the largest permitted relative motion.
        i, j = np.triu_indices(self.n, 1)
        bound = np.abs(self.arms).sum(2) + .48 * self.span[:, None]
        close = np.all(abs(self.centres[i] - self.centres[j]) < bound[i] + bound[j], axis=1)
        i, j = i[close], j[close]
        a = self.frames[i].transpose(0, 2, 1)
        b = self.frames[j].transpose(0, 2, 1)
        cross = np.cross(a[:, :, None, :], b[:, None, :, :]).reshape(len(i), 9, 3)
        norm = np.linalg.norm(cross, axis=2, keepdims=True)
        axes = np.concatenate([a, b, cross / np.maximum(norm, 1.e-9)], axis=1)
        axes[:, 6:] *= norm >= 1.e-7
        axes *= np.where((axes @ (self.centres[j] - self.centres[i])[:, :, None]) < 0., -1., 1.)
        da = np.concatenate([-axes * self.span[i, None, None], -abs(axes @ self.arms[i])], axis=2)
        db = np.concatenate([axes * self.span[j, None, None], -abs(axes @ self.arms[j])], axis=2)
        gap = (axes @ (self.centres[j] - self.centres[i])[:, :, None]).squeeze(-1)
        self.distance = gap.copy()
        gap += (da[:, :, 3:] + db[:, :, 3:]).sum(2)
        gap[(axes**2).sum(2) < .5] = -np.inf
        self.i, self.j, self.da, self.db, self.gap = i, j, da, db, gap
        self.initial = gap.max(1)
        self.seam = abs(self.initial) <= self.tol
        self.slack = np.minimum(self.span[i], self.span[j])
        self.floor = np.where(self.initial > self.tol, np.minimum(self.initial, .012 * self.slack),
                              self.initial - .024 * self.slack)
        self.floor[self.seam] = self.initial[self.seam]

    def gaps(self, z):
        v = z[6:].reshape(-1, 6)
        offset = self.distance + np.einsum("bki,bi->bk", self.da[:, :, :3], v[self.i, :3])
        offset += np.einsum("bki,bi->bk", self.db[:, :, :3], v[self.j, :3])
        return (self.gap + abs(offset) - self.distance
                + np.einsum("bki,bi->bk", self.da[:, :, 3:], v[self.i, 3:])
                + np.einsum("bki,bi->bk", self.db[:, :, 3:], v[self.j, 3:]))

    def safe(self, z):
        gaps = self.gaps(z).max(1)
        if np.any(gaps < self.floor - self.tol) or np.any(gaps[self.seam] > self.initial[self.seam] + self.tol):
            return False
        if np.any(gaps[self.mounted] > self.tol):
            return False
        if len(self.links):
            disp = z[6:].reshape(-1, 6)[:, :3] * self.span[:, None]
            if np.max(abs(np.diff(disp[self.links], axis=1))) > self.tol:
                return False
        return True

    def allowed_motion(self, free):
        """Eliminate forbidden relative translations before the image solve.

        Only the explicitly constrained coordinates enter the dense factorization.
        Camera and unrelated instance parameters keep their independent columns.
        """
        if not self.registration:
            return None
        axes = {i for a, b, _ in self.registration for i in (a, b)}
        selected = [6 + 6*i + d for i in sorted(axes) for d in range(3) if free[6 + 6*i + d]]
        if not selected:
            return None
        slots = {col: slot for slot, col in enumerate(selected)}
        rows = np.zeros((len(self.registration), 3, len(slots)))
        for row, (a, b, projection) in zip(rows, self.registration, strict=True):
            for i, sign in ((a, 1), (b, -1)):
                for d in range(3):
                    col = 6 + 6*i + d
                    if col in slots:
                        row[:, slots[col]] = sign * self.span[i] * projection[:, d]
        basis = null_space(rows.reshape(-1, len(slots)))
        independent = np.flatnonzero(free)
        independent = independent[~np.isin(independent, selected)]
        i, j = np.nonzero(basis)
        return csr_matrix((np.r_[np.ones(len(independent)), basis[i, j]],
                           (np.r_[independent, np.asarray(selected)[i]], np.r_[np.arange(len(independent)), j + len(independent)])),
                          shape=(self.width, len(independent) + basis.shape[1]))

    def equations(self, blocked):
        """Contact planes are hard constraints, including bearing chains and the ground."""
        # A corner may touch along two or three planes. Keeping the first
        # maximiser alone lets the other plane open up during optimisation.
        fixed, directions = np.nonzero(self.seam[:, None] & (self.gap >= -self.tol))
        changing = np.flatnonzero(blocked & ~self.seam)
        active = np.r_[fixed, changing]
        axis = np.r_[directions, self.gap.argmax(1)[changing]]
        n = len(active)
        ii = np.arange(n)[:, None]
        mat = np.zeros((n, self.width))
        coords = 6 + np.arange(6)
        mat[ii, coords + 6 * self.i[active, None]] = self.da[active, axis]
        mat[ii, coords + 6 * self.j[active, None]] = self.db[active, axis]
        # A true touching seam must never detach along another axis.
        mat = [mat]
        if len(self.links):
            locked = np.zeros((len(self.links), 3, self.width))
            for row, (a, b) in zip(locked, self.links, strict=True):
                for i, sign in ((a, 1), (b, -1)):
                    row[:, 6 + i*6:9 + i*6] = np.eye(3) * self.span[i] * sign
            mat.append(locked.reshape(-1, self.width))
        if self.shared_scale:
            scales = np.zeros((len(self.shared_scale), 3, self.width))
            for row, (a, b) in zip(scales, self.shared_scale, strict=True):
                for i, sign in ((a, 1), (b, -1)):
                    row[:, 9 + i*6:12 + i*6] = np.eye(3) * self.span[i] * sign
            mat.append(scales.reshape(-1, self.width))
        ground = np.zeros((len(self.foot), self.width))
        ground[np.arange(len(self.foot)), 7 + 6*self.foot] = self.span[self.foot]
        ground[np.arange(len(self.foot))[:, None], 9 + 6*self.foot[:, None] + np.arange(3)] = -abs(self.arms[self.foot, 1])
        mat.append(ground)
        return np.vstack(mat)

    def geometry(self, z):
        v = z[6:].reshape(-1, 6)
        centres = self.centres + self.span[:, None] * v[:, :3]
        return centres[:, None, :] + (self.points * (1. + v[:, None, None, 3:])).sum(3)

    def update(self, z, parts):
        v = z[6:].reshape(-1, 6)
        updates = {}
        changes = {}
        for i, p in enumerate(self.places):
            shift = self.span[i] * v[i, :3]
            candidate = dict(p, centerYUp=(self.centres[i] + shift).round(7).tolist(),
                             sizeYUp=(2 * self.half[i] * (1. + v[i, 3:])).round(7).tolist())
            if p.get("pivotYUp") is not None:
                candidate["pivotYUp"] = (np.array(p["pivotYUp"]) + shift).round(7).tolist()
            if p["id"] in self.protected:
                candidate = dict(p, centerYUp=(self.centres[i] + shift).tolist())
                if p.get("pivotYUp") is not None:
                    candidate["pivotYUp"] = (np.asarray(p["pivotYUp"]) + shift).tolist()
            candidate.pop("componentId")
            changes[p["id"]] = candidate
        for key, part in parts.items():
            new = [changes[p["id"]] for p in part["placements"]]
            item = {**part, "placements": new}
            joint = part.get("joint") or {}
            if joint.get("origin") is not None:
                original = part["placements"][0]
                shift = np.subtract(new[0]["centerYUp"], original["centerYUp"])
                item["joint"] = dict(joint, origin=(np.array(joint["origin"]) + shift).tolist())
            updates[key] = item
        return updates

def _camera(base, delta):
    d = float(base["distance"]) * math.exp(delta[2])
    image = base["image"]
    scale = float(image["scale"]) * math.exp(delta[3])
    offset = (np.asarray(image["offset"]) + delta[4:6]).tolist()
    w, h = image["aspect"]
    return dict(base, azimuthDeg=(base["azimuthDeg"] + math.degrees(delta[0])) % 360,
                elevationDeg=base["elevationDeg"] + math.degrees(delta[1]), distance=d,
                fovDeg=math.degrees(2 * math.atan(h / (2 * scale * d * w))),
                image={**image, "scale": scale, "offset": offset})


def _project(world, camera):
    right, up, eye = bo._basis(camera["azimuthDeg"], camera["elevationDeg"])
    image = camera["image"]
    w, h = image["aspect"]
    rel = world - camera["target"]
    distance = camera["distance"]
    axis = np.stack([right, -up * w / h], axis=1)
    depth = distance - rel @ eye
    return (rel @ axis) * ((image["scale"] * distance) / np.maximum(.01 * distance, depth))[:, :, None] + image["offset"]


def _jacobian(rig, z, base):
    """Twelve projections give the sparse derivative for all boxes, regardless of count."""
    step = 1.e-5
    positions = rig.geometry(z)
    current = _camera(base, z)
    px = _project(positions, current)
    jac = np.empty((*px.shape, 12))
    for axis in range(6):
        offset = z.copy()
        offset[axis] += step
        jac[..., axis] = (_project(positions, _camera(base, offset)) - px) / step
        offset = z.copy()
        offset[6+axis::6] += step
        jac[..., axis + 6] = (_project(rig.geometry(offset), current) - px) / step
    return px, jac


def _landmarks(px, jac, rows):
    indices, derivatives, residuals = [], [], []
    for i, box, span, weight in rows:
        for k in range(2):
            ends = px[i, :, k]
            ids = [ends.argmin(), ends.argmax()]
            confidence = weight[k::2]
            diffs = box[k::2] - ends[ids]
            vals = jac[i, ids, k]
            # Centre is more certain than the extent of an irregular shape.
            # When one edge is hidden only the exposed endpoint may vote.
            if min(confidence) > .35:
                conf = math.sqrt(min(confidence))
                changes = [(diffs.mean(), vals.mean(0), conf),
                           (diffs[1]-diffs[0], vals[1]-vals[0], conf * .32)]
            else:
                changes = [(d, v, c * .72) for d, v, c in zip(diffs, vals, confidence, strict=True)]
            for d, v, c in changes:
                if c > .03:
                    sigma = .010 + .045 * span[k]
                    robust = c / (sigma * math.sqrt(1. + (d / (.038 + .08 * span[k]))**2))
                    indices.append(i)
                    derivatives.append(v * robust)
                    residuals.append(d * robust)
    return np.array(indices, int), np.array(derivatives).reshape(-1, 12), np.array(residuals)


def _contours(px, jac, obs, edge):
    """Bidirectional outline constraints, including interior holes and local extrema."""
    size = obs.size
    offsets = np.linspace(0., 1., 15, endpoint=False)
    start, end = np.nonzero(np.sum(bo._BOX[:, None] != bo._BOX[None, :], axis=-1) == 1)
    a, b = start[start < end], end[start < end]
    samples = px[:, a, None] * (1 - offsets[:, None]) + px[:, b, None] * offsets[:, None]
    samples = samples.reshape(-1, 2) * size
    exposed = np.flatnonzero(cKDTree(edge).query(samples, distance_upper_bound=1.32)[0] < 1.32)
    points = samples[exposed]
    if not len(points):
        return np.array([], int), np.zeros((0, 12)), np.zeros(0)
    grid = np.floor(points / 2).astype(int)
    ids = np.unique(grid, axis=0, return_index=True)[1]
    points, exposed = points[ids], exposed[ids]
    forward = obs.tree.query(points)[1]
    target = obs.target[::2]
    backward = cKDTree(points).query(target)[1]
    ids = np.r_[exposed, exposed[backward]]
    diff = np.vstack((obs.target[forward] - points, target - points[backward]))
    line, step = np.divmod(ids, len(offsets))
    instance, seg = np.divmod(line, len(a))
    t = offsets[step, None, None]
    derivative = (1. - t) * jac[instance, a[seg]] + t * jac[instance, b[seg]]
    # Use equal arc length weights. Cap the pull from isolated outliers.
    factor = .30 / np.sqrt(1. + np.sum(diff**2, axis=1) / (max(size) * .034)**2)
    return (np.repeat(instance, 2), (derivative * size[None, :, None] * factor[:, None, None]).reshape(-1, 12),
            (diff * factor[:, None]).ravel())


def _frame(px, jac, obs):
    # A cropped extremity cannot leave a boundary trace in the viewport.
    lower = np.minimum(.006, obs.target.min(0) / obs.size)
    upper = np.maximum(.994, (obs.target.max(0) + 1) / obs.size)
    delta = np.clip(px, lower, upper) - px
    index = np.nonzero(delta)
    return index[0], jac[index] * 840., delta[index] * 840.


def _step(rig, z, terms, local=None, *, uniform=False):
    ids, data, residual = (np.concatenate(items) for items in zip(*terms, strict=True))
    cols = np.tile(np.arange(12), (len(ids), 1))
    cols[:, 6:] += 6 * ids[:, None]
    j = csr_matrix((data.ravel(), cols.ravel(), 12*np.arange(len(ids)+1)), shape=(len(ids), rig.width))
    prior = np.r_[.042, .068, .32, .047, .024, .024, rig.prior.ravel()]
    limit = np.r_[.095, .122, .50, .090, .044, .044, rig.limit.ravel()]
    if uniform:
        # The three columns describe a single fractional change. Charge
        # the mean of the three squared priors, not their sum.
        prior[6:].reshape(-1, 6)[:, 3:] *= math.sqrt(3.)
        limits = limit[6:].reshape(-1, 6)[:, 3:]
        limits[:] = limits.min(axis=1, keepdims=True)
    if local is not None:
        limit[:6] = 0.
        limit[6:].reshape(-1, 6)[~local] = 0.
        if not np.any(limit):
            return z
    system, rhs = j.T @ j, j.T @ (residual + j @ z)
    system.setdiag(system.diagonal() + 1 / prior**2)
    free = limit > 0.
    # A verified local drawing allows a change of world scale, never
    # independent stretching of its axes. Give all three the same unknown.
    if uniform:
        scale = free[6:].reshape(-1, 6)[:, 3:]
        scale[:, 1:] = False
    basis = rig.allowed_motion(free)
    if uniform and free[9::6].any():
        if basis is None:
            columns = np.flatnonzero(free)
            basis = csr_matrix((np.ones(len(columns)), (columns, np.arange(len(columns)))),
                               shape=(rig.width, len(columns)))
        rows = np.arange(rig.width)
        rows[10::6] = rows[9::6]
        rows[11::6] = rows[9::6]
        basis = basis[rows]
    if basis is not None and not basis.shape[1]:
        return z
    blocked = np.zeros(len(rig.initial), bool)
    for _ in range(12):
        planes = rig.equations(blocked)
        constraint = csr_matrix(planes / (rig.tol * .035))
        a = system + constraint.T @ constraint
        y = np.zeros_like(z)
        if basis is None:
            y[free] = spsolve(a.tocsr()[free][:, free], rhs[free])
        else:
            y = basis @ spsolve((basis.T @ a @ basis).tocsr(), basis.T @ rhs)
        if not np.isfinite(y).all():
            return z
        gaps = rig.gaps(y).max(1)
        # A declared mount may initially overlap its host. If a step
        # pulls it free, keep its contact plane in the next linear solve
        # instead of discarding unrelated translations with the trial.
        collisions = gaps < rig.floor - rig.tol
        if local is None:
            # A fixed-lens local edit must still report an incompatible
            # requested shift to its caller, without moving its neighbours.
            collisions |= rig.mounted & (gaps > rig.tol)
        over = (abs(y) > limit * 1.00001) & free
        if np.any(collisions & ~blocked):
            blocked |= collisions
        elif np.any(over):
            diag = system.diagonal()
            diag[over] += 12. * (abs(y[over]) / limit[over])**2 / prior[over]**2
            system.setdiag(diag)
        else:
            break
    ratio = np.max(abs(y[limit > 0.]) / limit[limit > 0.])
    if ratio > 1.:
        y /= ratio
    return y


def _observation_terms(i, box, row, px, jac, *, scale=False):
    lo, hi = px[i].argmin(0), px[i].argmax(0)
    first, last = jac[i, lo, [0, 1]], jac[i, hi, [0, 1]]
    span = np.maximum(np.subtract(box[2:], box[:2]), bo.THRESHOLDS["MIN_BOX"])
    # The shift tolerance is radial in the two normalised image axes.
    sigma = span * bo.THRESHOLDS["PART_SHIFT"] / math.sqrt(2.)
    yield np.array([i, i]), (first + last) * .5 / sigma[:, None], -np.array([row["dx"], row["dy"]]) / sigma
    if scale:
        # The measured ratio is the square root of the projected area ratio.
        size = np.ptp(px[i], axis=0)
        derivative = np.mean((last - first) / size[:, None], axis=0)
        tolerance = math.log(bo.THRESHOLDS["PART_SCALE"])
        yield np.array([i]), derivative[None, :] / tolerance, np.array([-math.log(row["ratio"]) / tolerance])


def _retain_insert_depth(rig, parts, step):
    """A visible box can omit the inserted end. Project a proposed resize
    back to the authored size and axial separation, leaving the tangential
    shift for image fitting. A rigid-only pass has no scale to compensate.
    """
    delta = step[6:].reshape(-1, 6)
    indices = {p["id"]: i for i, p in enumerate(rig.places)}
    resizing = delta[:, 3:].any(1)
    for i in np.flatnonzero(resizing):
        place = rig.places[i]
        part = parts[place["componentId"]]
        mounts_in = set(part.get("mountOn") or ()) & set(part.get("embedIn") or ())
        if not mounts_in:
            continue
        if len(mounts_in) != 1:
            return False
        host = parts[next(iter(mounts_in))]
        if len(host["placements"]) != 1 or host.get("joint"):
            return False
        anchor, = host["placements"]
        if mounts.signed_gap(place, anchor) >= 0:
            continue
        j = indices[anchor["id"]]
        axis = rig.centres[i] - rig.centres[j]
        if not axis.any() or resizing[j]:
            return False
        offset = delta[i, :3] * rig.span[i]
        relative = offset - delta[j, :3] * rig.span[j]
        shift = (offset - axis * (relative @ axis) / (axis @ axis)) / rig.span[i]
        if np.any(abs(shift) > rig.limit[i, :3]):
            return False
        delta[i, :3] = shift
        delta[i, 3:] = 0.
    return True


def fit_drawings(parts, length, camera, deviations, *, resize, local=False):
    """Refine the measured lens and instance frames together. No local mesh is edited.

    Lock unobserved placements and keep the constraints from the initial plan.
    A caller must verify the exact candidate on the full drawing projection.
    """
    rows = {r["id"]: r for r in deviations if not r.get("hidden") and not r.get("visibleOnly")}
    places = bo.placements_of({"components": parts})
    rig = Rig(parts, places, length)
    z = np.zeros(rig.width)
    px, jac = _jacobian(rig, z, camera)
    terms = []
    for i, p in enumerate(places):
        row = rows.get(p["id"])
        part = parts[p["componentId"]]
        if (not row or part.get("joint") or p.get("pivotYUp") is not None or p.get("spanSeat")
                or min(p["imageBox"][:2]) <= 0 or max(p["imageBox"][2:]) >= 1):
            rig.limit[i] = 0.
            continue
        scale = (resize and len(part["placements"]) == 1 and np.all(rig.limit[i, 3:] > 0)
                 and abs(math.log(row["ratio"])) > math.log(bo.THRESHOLDS["PART_SCALE"])
                 and np.all(np.ptp(px[i], axis=0) > 0))
        if not scale:
            rig.limit[i, 3:] = 0.
        terms.extend(_observation_terms(i, p["imageBox"], row, px, jac, scale=scale))
    if not terms or (resize and not rig.limit[:, 3:].any()):
        return None
    moving = None
    if local:
        # The lens may already be correct. A joint step can move in-tolerance
        # instances to compensate for a different member's landmark error.
        moving = np.array([p["id"] in rows and bool(bo.deviation_issues([rows[p["id"]]])) for p in places])
        if not moving.any():
            return None
    step = _step(rig, z, terms, moving, uniform=True)
    if resize and not _retain_insert_depth(rig, parts, step):
        return None
    return drawing_trial(parts, length, rig, step, camera, local=local)


def drawing_trial(parts, length, rig, step, camera, *, local=False):
    """Apply only a verified rigid translation or uniform instance scale, keeping the prototype untouched."""
    from . import plan

    places = rig.places
    change = step[6:].reshape(-1, 6)
    if (not np.isfinite(step).all() or np.any(abs(change) > rig.limit + 1.e-10)
            or np.any(change[:, 3:] != change[:, 3:4])):
        return None
    if not np.any(step[6:]) or not rig.safe(step):
        return None
    pose = camera if local else _camera(camera, step)
    if not bo.EL_RANGE[0] <= pose["elevationDeg"] <= bo.EL_RANGE[1]:
        return None
    edits = {}
    for i, p in enumerate(places):
        delta = step[6 + 6*i:12 + 6*i]
        update = {}
        if delta[:3].any():
            update["centerYUp"] = (rig.centres[i] + rig.span[i] * delta[:3]).tolist()
        if delta[3]:
            update["sizeYUp"] = (np.asarray(p["sizeYUp"]) * (1. + delta[3])).tolist()
        edits[p["id"]] = update
    proposed = {cid: {**part, "placements": [{**p, **edits[p["id"]]} for p in part["placements"]]}
                for cid, part in parts.items()}
    plan.check_fit(parts, proposed, length)
    mounts.validate_parents(proposed)
    return proposed, pose


def translate_outliers(parts, length, camera, deviations):
    """One constrained translation step at fixed camera, rotation and dimensions.

    Propose changes only for measured centres outside tolerance. A hidden or
    cropped face is not evidence for moving the centre of the entire part.
    The caller verifies the proposal against the full drawing silhouettes.
    """
    from . import plan

    rows = {r["id"]: r for r in deviations if not r.get("hidden") and not r.get("visibleOnly")
            and r["shift"] > bo.THRESHOLDS["PART_SHIFT"]}
    places = bo.placements_of({"components": parts})
    moving = np.array([p["id"] in rows and not parts[p["componentId"]].get("joint")
                       and p.get("pivotYUp") is None and not p.get("spanSeat") for p in places])
    if not moving.any():
        return None
    rig = Rig(parts, places, length)
    rig.limit[:, 3:] = 0.
    rig.limit[rig.foot, 1] = 0.
    z = np.zeros(rig.width)
    px, jac = _jacobian(rig, z, camera)
    terms = []
    for i in np.flatnonzero(moving):
        p = places[i]
        terms.extend(_observation_terms(i, p["imageBox"], rows[p["id"]], px, jac))
    step = _step(rig, z, terms, moving)
    if not np.any(step) or not rig.safe(step):
        gaps = rig.gaps(step).max(1)
        detached = np.flatnonzero(rig.mounted & (gaps > rig.tol))
        if len(detached):
            details = ", ".join(
                f"{places[rig.i[k]]['id']} / {places[rig.j[k]]['id']} ({gaps[k]:.6g} m)"
                for k in detached
            )
            raise ValueError(
                f"Fitting the image would open a gap at mountOn: {details}. "
                "Check imageBox, camera and 3D placement together. The current positions have been kept."
            )
        return None
    centres = rig.centres + rig.span[:, None] * step[6:].reshape(-1, 6)[:, :3]
    edits = {places[i]["id"]: centres[i].tolist() for i in np.flatnonzero(moving)}
    proposed = {cid: {**part, "placements": [
        dict(p, centerYUp=edits[p["id"]]) if p["id"] in edits else p for p in part["placements"]
    ]} for cid, part in parts.items()}
    plan.check_fit(parts, proposed, length)
    mounts.validate_parents(proposed)
    return proposed


def solve(parts, length, base, obs, check, *, steps=7, seconds=5.):
    """Only return a coherent improvement that survives a fresh ray test."""
    from . import plan
    end = time.monotonic() + seconds
    places = bo.placements_of({"components": parts})
    rig = Rig(parts, places, length)
    z = np.zeros(rig.width)
    before, rows, edge = obs.measure(base, places)
    best, winner = before, None
    if len(rows) < 2:
        return None
    # A single bad landmark must not move a measured camera and all the
    # well-registered objects around it. Solve that subproblem in isolation.
    deviations = bo.part_deviations(base, places, visibility=True)
    suspect = {r["id"] for r in deviations if not r.get("hidden") and bo.deviation_issues([r])}
    local = None
    if 0 < len(suspect) <= len(rows) / 3:
        local = np.array([p["id"] in suspect for p in places])
    for iteration in range(steps):
        check()
        if time.monotonic() >= end:
            break
        px, jac = _jacobian(rig, z, base)
        marks = _landmarks(px, jac, rows)
        trace = _contours(px, jac, obs, edge)
        # A contour yields hundreds of closely spaced samples. Balance by
        # observations so a long exterior cannot suppress every interior cue.
        weight = np.clip(np.sqrt(len(trace[0]) / max(1, len(marks[0]))), 1., 6.)
        terms = [(marks[0], marks[1] * weight, marks[2] * weight), trace, _frame(px, jac, obs)]
        y = _step(rig, z, terms, local)
        if np.linalg.norm(y - z) < .0005:
            break
        for amount in (1., .52, .23):
            candidate = z + (y-z)*amount
            if not rig.safe(candidate):
                continue
            camera = _camera(base, candidate)
            if not bo.EL_RANGE[0] <= camera["elevationDeg"] <= bo.EL_RANGE[1]:
                continue
            revised = rig.update(candidate, parts)
            current = bo.placements_of({"components": revised})
            px_new = bo.project_boxes(camera, current)
            # Correct a minor frame drift with the principal point before
            # comparing. Never accept a shape that needs a different crop.
            low = np.maximum(-px_new.min((0, 1)), 0.)
            high = np.maximum(px_new.max((0, 1)) - 1., 0.)
            offset = np.clip(low - high, -.008, .008) if local is None else np.zeros(2)
            candidate[4:6] += offset
            camera = _camera(base, candidate)
            trial, marks, outline = obs.measure(camera, current, px_new + offset)
            if better(trial, best):
                try:
                    plan.check_fit(parts, revised, length)
                except ValueError:
                    continue
                if mounts.distant_bearings(revised, length):
                    continue
                z, rows, edge, best = candidate, marks, outline, trial
                winner = revised, camera, {"before": before, "after": best, "iterations": iteration + 1}
                break
        else:
            break
    return winner


def _refresh(mask, places, camera, original):
    """Re-evaluate public camera metrics at the original blockout resolution."""
    scene = bo._Scene(places)
    scene.target = np.asarray(camera["target"])
    scene.rel = scene.corners - scene.target
    evidence = [(i, p["imageBox"]) for i, p in enumerate(places) if p.get("imageBox")]
    target = bo._Target(mask, evidence)

    def measure(view):
        image = view["image"]
        x = np.array([view["azimuthDeg"], view["elevationDeg"], math.log(view["distance"] / scene.radius),
                      math.log(image["scale"] * target.w), *np.multiply(image["offset"], [target.w, target.h])])
        return bo._measure(scene, target, x)

    best = measure(camera)
    other = []
    for view in original.get("candidates") or []:
        if not bo.distinct_direction(view, camera):
            continue
        alt = measure(view)
        if alt["score"] > best["score"] + bo.THRESHOLDS["AMBIGUOUS_GAP"]:
            return None
        if best["score"] - alt["score"] <= bo.THRESHOLDS["AMBIGUOUS_GAP"]:
            other.append(alt)
    return bo._describe(scene, target, best, [best, *other] if other else [], mask.shape)


_OUTLINE_FAILURE = "The whole foreground silhouette failed the minimum overlap."
_VOID_FAILURE = "The layout fills a large negative space between visible members."


def gap_blocked(obs, metrics):
    return len(obs._indices) > obs._cutoff and max(metrics["voidCovered"], metrics["worstOpening"]) > _GAP_OCCUPIED


def openings(obs, *, polygons=None, surface=None):
    """An enclosing box is evidence about a single connected opening, never about a collection of separate gaps."""
    result = []
    for i, region in enumerate(obs.regions[1:], 1):
        x, y, w, h, area = map(int, region)
        low = np.array([x, y]) / obs.size
        high = np.array([x + w - 1, y + h - 1]) / obs.size
        entry = {"bounds": [*low.tolist(), *high.tolist()], "pixels": area}
        if polygons is not None:
            entry["enclosed"] = any(np.all(low >= xy.min(0)) and np.all(high <= xy.max(0)) for xy in polygons)
        if surface is not None:
            window = np.s_[y:y+h, x:x+w]
            entry["covered"] = float(np.count_nonzero(surface[window] & (obs.labels[window] == i)) / area)
        result.append(entry)
    return result


def _blockers(parts, length, camera, metrics, obs):
    issues = mounts.distant_bearings(parts, length)
    if camera["iou"] < bo.THRESHOLDS["IOU_PASS"]:
        issues.append(_OUTLINE_FAILURE)
    if metrics["clipping"] > .025 and not (
        obs.mask[[0, -1]].any() or obs.mask[:, [0, -1]].any()
    ):
        issues.append("Extremities extend beyond the full reference frame.")
    if gap_blocked(obs, metrics):
        # A solid envelope cannot describe an internal cutout. Require a
        # layout change only for spaces between multiple independent parts.
        polygons = bo.project_boxes(camera, bo.placements_of({"components": parts}))
        if any(not row["enclosed"] for row in openings(obs, polygons=polygons)):
            issues.append(_VOID_FAILURE)
    return issues


def snapshot(parts):
    """The minimum reversible state of a layout solve, without images or build instructions."""
    return deepcopy({key: {"placements": item["placements"], "joint": item.get("joint")}
                     for key, item in parts.items()})


def _still_best(previous, revised):
    """Whether the plan before a revision agrees with the picture at least as well. The loss weighs all measurements together.
    The outline of plain boxes alone moves by a few percent when parts go to where they are seen, so it decides only by more."""
    return (previous["loss"] <= revised["loss"] or previous["iou"] > revised["iou"] + .04
            or previous["voidCovered"] < revised["voidCovered"] - .04)


def calibrate(state, mask, camera, check):
    """Compare bounded camera fits and the previous plan using common measurements."""
    check()
    parts = {k: state["components"][k] for k in state["order"]}
    length = state["targetLength"]
    obs = Observation(mask)
    places = bo.placements_of({"components": parts})
    before = obs.measure(camera, places)[0]
    rejected = _blockers(parts, length, camera, before, obs)
    best = parts, camera, before, rejected
    evidence = {"before": before, "selected": "plan", "iterations": 0,
                "mountPlanes": {key: sorted(axes) for key, axes in mounts.mounted_planes(parts).items()}}
    end = time.monotonic() + 6.
    views = camera.get("candidates") or [camera]
    # A front/back ambiguity must not be resolved by moving boxes around.
    if all(bo._angle_gap(view["azimuthDeg"], camera["azimuthDeg"]) < 12 for view in views):
        for view in views[:3]:
            check()
            if time.monotonic() >= end:
                break
            result = solve(parts, length, view, obs, check, seconds=end-time.monotonic())
            if not result:
                continue
            revised, pose, report = result
            current = bo.placements_of({"components": revised})
            calibrated = _refresh(mask, current, pose, camera)
            if not calibrated or calibrated["iou"] < camera["iou"]:
                continue
            metrics = obs.measure(calibrated, current)[0]
            hard = _blockers(revised, length, calibrated, metrics, obs)
            if better(metrics, before) and (len(hard), metrics["loss"]) < (len(best[3]), best[2]["loss"]):
                best = revised, calibrated, metrics, hard
                evidence.update(selected="solver", iterations=report["iterations"])

    prior = state.get("layoutPrior") or {}
    if (prior and prior.get("order") == state["order"] and prior.get("length") == length
            and not any(c.get("fitting") for c in parts.values())
            and not any(c.get("fitting") for c in prior["components"].values())):
        old = prior["components"]
        old_places = bo.placements_of({"components": old})
        if [(p["id"], p.get("imageBox")) for p in old_places] == [(p["id"], p.get("imageBox")) for p in places]:
            previous = obs.measure(prior["camera"], old_places)[0]
            evidence["previous"] = previous
            problems = _blockers(old, length, prior["camera"], previous, obs)
            # Keep the last viable plan unless a revision helps the drawing
            # or resolves an actual structural blocker.
            if (len(problems) < len(best[3])
                    or (len(problems) == len(best[3]) and _still_best(previous, best[2]))):
                best = old, prior["camera"], previous, problems
                evidence.update(selected="previous", iterations=0)
    if not best[3] and not state.get("planFeedback"):
        # An OBB can grow into a genuinely empty space. Keep a feasible
        # alternative until we have actual surface rays, including its lens.
        saved = None
        if evidence["selected"] == "solver" and not set(rejected) - {_OUTLINE_FAILURE}:
            saved = {"original": snapshot(parts), "camera": camera}
        elif evidence["selected"] == "previous":
            saved = prior.get("alternative")
        if saved and saved["original"] != snapshot(best[0]):
            evidence["alternative"] = {**saved, "expected": snapshot(best[0])}
    parts, camera, after, blockers = best
    evidence.update(after=after, blockers=blockers)
    return parts, camera, evidence
