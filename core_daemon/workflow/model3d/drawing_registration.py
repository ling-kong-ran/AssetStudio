"""Align registered orthographic drawings against a foreground without changing local geometry.

The working projection supplies correspondences, never an approval. The caller rechecks
the exact transforms and all registered drawings on the original measurement grid.
"""
from __future__ import annotations

import math

import numpy as np

from . import blockout as bo, layout_fit as fit, reference_fit as rf


def _visible(ctx, models, matrices, camera, size):
    target = np.asarray(camera["target"])
    lens = rf.camera_values(camera)
    rays = rf._rays(target, lens, size)

    def samples():
        for model, matrix in zip(models, matrices, strict=True):
            ctx.check_cancelled()
            yield model.sample(0, matrix, target, lens, size, rays)

    w, h = size
    depth = np.full(w*h, np.inf, np.float32)
    owners = np.full(w*h, -1, np.int32)
    for i, pixels, _, _, _ in rf.front_hits(samples(), depth):
        owners[pixels] = i
    return owners.reshape(h, w), depth, rays


def _boundary_term(rig, step, camera, matrices, frame, target, iteration):
    from . import contour_fit

    owners, depth, rays = frame
    h, w = owners.shape
    current = contour_fit._outline(owners >= 0, w)
    left, right, distance = contour_fit._align(current, target, w, max(.004, .027 * .89**iteration))
    x, y = current[0][left].astype(int).T
    pixels = y*w + x
    indices = owners[y, x]
    points = rays[0] + rays[1][pixels] * depth[pixels, None]
    local = (points - matrices[indices, :, 3]) / (1 + step[9::6][indices, None])
    origin = np.asarray(camera["target"])
    lens = rf.camera_values(fit._camera(camera, step))
    uv = rf.project(points, origin, lens, h/w) * w
    # Differentiate the visible point, not a corner of its bounding box. The three
    # scale coordinates are tied by _step, so the uniform derivative occurs once.
    jac = np.zeros((len(indices), 2, 12))
    eps = 1.e-5
    for axis in range(6):
        delta = step.copy()
        delta[axis] += eps
        view = rf.camera_values(fit._camera(camera, delta))
        jac[:, :, axis] = (rf.project(points, origin, view, h/w) * w - uv) / eps
    for axis in range(3):
        moved = points.copy()
        moved[:, axis] += eps * rig.span[indices]
        jac[:, :, 6 + axis] = (rf.project(moved, origin, lens, h/w) * w - uv) / eps
    jac[:, :, 9] = (rf.project(points + eps*local, origin, lens, h/w) * w - uv) / eps
    weight = 1 / np.sqrt(1 + (distance / (w*.035))**2)
    residual = target[0][right] - uv
    return (np.repeat(indices, 2), (jac * weight[:, None, None]).reshape(-1, 12),
            (residual * weight[:, None]).ravel())


def _permitted(rig, parts, observations, scalable):
    seen = {r["id"] for r in observations if not r.get("hidden") and not r.get("visibleOnly")}
    for i, place in enumerate(rig.places):
        part = parts[place["componentId"]]
        box = place.get("imageBox")
        if (place["id"] not in seen or not box or min(box[:2]) <= 0 or max(box[2:]) >= 1
                or part.get("joint") or place.get("pivotYUp") is not None or place.get("spanSeat")):
            rig.limit[i] = 0.
        if (place["componentId"] not in scalable or len(part["placements"]) != 1 or part.get("embedIn")
                or not rig.limit[i, 3:].all()):
            rig.limit[i, 3:] = 0.


def _calibrate(rig, step, camera, trace, rows, previous, stiffness):
    """Re-solve a trial that would displace a landmark, constraining just the offending observation."""
    px, jac = fit._jacobian(rig, step, camera)
    weight = stiffness * math.sqrt(len(trace[0]) / len(rows))
    terms, landmarks = [trace], []
    for i, p in enumerate(rig.places):
        row = rows.get(p["id"])
        if not row or row.get("hidden") or row.get("visibleOnly") or not np.ptp(px[i], axis=0).all():
            continue
        factor = weight if p["id"] in previous else 2*weight
        centre, scale = fit._observation_terms(i, p["imageBox"], row, px, jac, scale=True)
        landmarks.append((i, p, centre, scale))
        for ids, j, error in (centre, scale):
            terms.append((ids, factor*j, factor*error))
    proposal = fit._step(rig, step, terms, uniform=True)
    forecast = fit._project(rig.geometry(proposal), fit._camera(camera, proposal))
    penalty = []
    for i, p, centre, scale in landmarks:
        bounds = [*forecast[i].min(0), *forecast[i].max(0)]
        predicted = bo._deviation(p["id"], p["imageBox"], bounds)
        # Previously aligned instances are protected both here and on the final rendering.
        factor = weight * (2 if p["id"] in previous else 5)
        if predicted["shift"] > bo.THRESHOLDS["PART_SHIFT"]:
            ids, j, error = centre
            penalty.append((ids, factor*j, factor*error))
        if abs(math.log(predicted["ratio"])) > math.log(bo.THRESHOLDS["PART_SCALE"]):
            ids, j, error = scale
            penalty.append((ids, factor*j, factor*error))
    if penalty:
        proposal = fit._step(rig, step, terms + penalty, uniform=True)
    return proposal


def _displacement(rows, previous):
    """A trial lens can be sharp but displace a previously aligned instance.

    Price the worst new error in frame widths. Using the worst one avoids
    changing the balance when unrelated instances are added to the scene.
    """
    worst = 0.
    for row in rows.values():
        if row["id"] in previous:
            continue
        if row.get("hidden"):
            worst = max(worst, 1.)
            continue
        shift = max(0., row["shift"] - bo.THRESHOLDS["PART_SHIFT"])
        size = max(0., abs(math.log(row["ratio"])) - math.log(bo.THRESHOLDS["PART_SCALE"]))
        worst = max(worst, shift + size)
    return worst


def proposals(ctx, parts, length, camera, mask, models, transforms, original, *, scalable):
    """Return feasible camera/instance proposals. Never deform a drawing or rebind two parts."""
    from . import contour_fit

    places = bo.placements_of({"components": parts})
    if len(places) < 2 or sum(bool(p.get("imageBox")) for p in places) < 2:
        return
    rig = fit.Rig(parts, places, length)
    observations = bo.part_deviations(camera, places, visibility=True)
    _permitted(rig, parts, observations, scalable)
    if not rig.limit.any():
        return
    ref = rf.Silhouette(mask, mask.shape[1])
    target = contour_fit._outline(ref.mask, ref.size[0])
    transforms = np.asarray(transforms)
    previous = {r["id"] for r in original if r.get("imageBox") and bo.deviation_issues([r])}

    def measure(step):
        delta = step[6:].reshape(-1, 6)
        matrices = transforms.copy()
        matrices[:, :, 3] += rig.span[:, None] * delta[:, :3]
        matrices[:, :, :3] *= 1 + delta[:, 3, None, None]
        view = fit._camera(camera, step)
        sample = _visible(ctx, models, matrices, view, ref.size)
        loss, score = ref.match(sample[0])
        current = [dict(p, centerYUp=m[:, 3].tolist(), sizeYUp=(np.asarray(p["sizeYUp"]) * (1 + s)).tolist())
                   for p, m, s in zip(places, matrices, step[9::6], strict=True)]
        rows = {r["id"]: r for r in bo.part_deviations(view, current, visibility=True)}
        cost = loss + ref.size[0] * _displacement(rows, previous)
        return matrices, view, sample, cost, score, rows

    zero = np.zeros(rig.width)
    start = measure(zero)
    strongest = {}
    # Both boundaries and landmarks are noisy. Start with the local marks,
    # then give the boundary more weight if the marks do not explain it.
    for stiffness in (2., 1., .5):
        step, measured = zero, start
        iteration = 0
        while True:
            ctx.check_cancelled()
            matrices, _, frame, loss, iou, rows = measured
            missed = frozenset(k for k, r in rows.items() if bo.deviation_issues([r]))
            if (iou >= bo.THRESHOLDS["IOU_PASS"] and missed <= previous and step[6:].any()
                    and (missed not in strongest or loss < strongest[missed][0])):
                strongest[missed] = loss, step
            trace = _boundary_term(rig, step, camera, matrices, frame, target, iteration)
            proposal = _calibrate(rig, step, camera, trace, rows, previous, stiffness)
            for fraction in (1., .5, .25, .125):
                trial = step + fraction * (proposal - step)
                if not rig.safe(trial) or not bo.EL_RANGE[0] <= fit._camera(camera, trial)["elevationDeg"] <= bo.EL_RANGE[1]:
                    continue
                candidate = measure(trial)
                # Restore a displaced mark even if that trades a few contour
                # pixels. Both gates remain mandatory in the full-resolution test.
                if candidate[3] < loss - 1.e-5:
                    step, measured = trial, candidate
                    break
            else:
                break
            iteration += 1
        if not (unobstructed := strongest.pop(frozenset(), None)):
            continue
        # The caller checks the full-resolution mask, all openings and the original
        # landmarks. Resume the search only when that independent test rejects it.
        proposal = fit.drawing_trial(parts, length, rig, unobstructed[1], camera)
        if proposal:
            yield proposal
    for missed in sorted(strongest, key=lambda k: (len(k), strongest[k][0])):
        proposal = fit.drawing_trial(parts, length, rig, strongest[missed][1], camera)
        if proposal:
            yield proposal
