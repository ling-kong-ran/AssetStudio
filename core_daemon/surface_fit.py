"""Sub-voxel fitting of Surface Nets to consistent orthographic contours."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _contour(mask, name, camera):
    """Crop and orient rows along +Z (plan: +Y) and columns along +X or +Y."""
    left, right, top, bottom = map(int, camera["bbs"][name])
    crop = mask[top:bottom, left:right]
    if name in ("front", "back", "right", "left"):
        return crop[::-1, ::-1] if name in ("back", "left") else crop[::-1]
    flip_u, flip_v = camera["flip_top"]
    if flip_u:
        crop = crop[:, ::-1]
    if flip_v:
        crop = crop[::-1]
    if camera["top_y_horiz"]:
        return crop.T if name == "top" else crop[::-1].T
    return crop[::-1] if name == "top" else crop


def _spans(mask):
    """Return the two boundaries of each row. Reject holes, gaps or branches."""
    low = mask.argmax(axis=1)
    high = mask.shape[1] - mask[:, ::-1].argmax(axis=1)
    if not np.array_equal(high-low, mask.sum(axis=1)):
        return None
    return np.column_stack((low, high)) - mask.shape[1]*.5


def _plan_radius(mask, edges):
    """Measure the normalized plan radius as a periodic function of angle."""
    columns = _spans(mask.T)
    if columns is None:
        return None
    h, w = mask.shape
    x = np.r_[edges.ravel(), np.repeat(np.arange(w)+.5-w/2, 2)] * (2/w)
    y = np.r_[np.repeat(np.arange(h)+.5-h/2, 2), columns.ravel()] * (2/h)
    # Average radial samples over a short arc to suppress the source pixel grid.
    angle = np.rint(np.arctan2(y, x)*(256/np.pi)).astype(int) % 512

    def accumulate(weights):
        return gaussian_filter1d(np.bincount(angle, weights, minlength=512).astype(float), 6, mode="wrap")

    radius = accumulate(np.hypot(x, y)) / np.maximum(accumulate(None), 1e-9)
    # Only refine rounded plans. Flat sides and corners carry hard-edge evidence.
    if np.max(np.abs(radius-1)) > .09:
        return None
    return np.r_[radius, radius[0]]


def _profile(edges, pixel, z, half, height):
    """Filter squared widths, which vary smoothly even at a rounded pole."""
    center = edges.mean(axis=1)*pixel
    square = (np.ptp(edges, axis=1)*(.5*pixel/half))**2
    # Odd extension through rounded endpoints keeps their radius at zero.
    # Extend a flat end evenly instead. Its rim is locked during projection.
    flat = square[[0, -1]] > .10
    n = len(edges)
    grid = (np.arange(-n, 2*n)+.5-n/2) * (height/n)
    values = np.r_[square[::-1]*(1 if flat[0] else -1), square,
                   square[::-1]*(1 if flat[1] else -1)]
    width = np.interp(z, grid, gaussian_filter1d(values, max(1., 1.1/pixel)))
    # Filtering rounds off maxima visible in plan. Restore the measured peak
    # with a one-voxel falloff, without inflating narrower sections or tips.
    gap = half*(np.sqrt(width.max())-np.sqrt(np.maximum(width, 0)))
    width += (square.max()-width.max())*np.exp(-.5*gap**2)
    mid = np.interp(z, grid[n:2*n], gaussian_filter1d(center, max(1., 1.1/pixel)))
    return mid, width, flat


def _edge_error(points, edges, axis, levels, target):
    """Mean distance to both observed outlines at horizontal mesh cuts."""
    a, b = edges.T
    x, y = points[:, axis].T
    lo, hi = np.minimum(y[a], y[b]), np.maximum(y[a], y[b])
    start = np.searchsorted(levels, lo)
    counts = np.searchsorted(levels, hi)-start
    ids = np.repeat(np.arange(len(edges)), counts)
    row = start[ids] + np.arange(len(ids)) - (np.cumsum(counts)-counts)[ids]
    i, j = a[ids], b[ids]
    crossing = x[i] + (levels[row]-y[i])*(x[j]-x[i])/(y[j]-y[i])
    left = np.full(len(levels), np.inf)
    right = np.full(len(levels), -np.inf)
    np.minimum.at(left, row, crossing)
    np.maximum.at(right, row, crossing)
    return float(np.mean(np.abs(np.column_stack((left, right))-target)))


def _unsafe_faces(old, new, quads):
    """Check signed areas at all four corners, covering both possible diagonals."""
    unsafe = np.zeros(len(quads), bool)
    for i in range(4):
        a, b, c = quads[:, [i-1, i, (i+1) % 4]].T

        def cross(points):
            return np.cross(points[a]-points[b], points[c]-points[b])

        before, after = cross(old), cross(new)
        unsafe |= np.sum(before*after, axis=1) < .25*np.sum(before*before, axis=1)
    return unsafe


def fit_multiview_surface(verts, quads, masks, camera):
    """Project existing vertices onto a sweep estimated from three orthogonal views.

    Work in voxel units in the calibrated frame. Never change the index buffer.
    If the evidence is ambiguous or a safety check fails, keep the original mesh.
    """
    report = {"method": "contour_sweep", "applied": False, "movedVertices": 0,
              "maxShiftVoxels": 0.}

    def skip(reason):
        return verts, {**report, "reason": reason}

    planes = {"front": (0, 2), "back": (0, 2), "right": (1, 2), "left": (1, 2),
              "top": (0, 1), "bottom": (0, 1)}
    if len({planes[k] for k in masks}) < 3:
        return skip("missing_orthogonal_view")
    voxel = camera["vox"]
    sizes = np.asarray(camera["dims"])/voxel
    if sizes.min() < 12:
        return skip("thin_structure")
    z = np.linspace(-sizes[2]/2-1, sizes[2]/2+1, int(sizes[2]*4)+9)
    profiles, plans, evidence = [[], []], [], {}
    flat = np.zeros(2, bool)
    for k, mask in masks.items():
        u, v = planes[k]
        source = _contour(mask, k, camera)
        pixel = 1/(camera["scales"][k]*voxel)
        if min(source.shape) < 20 or np.max(abs(np.asarray(source.shape)*pixel-sizes[[v, u]])) > 1:
            return skip("inconsistent_scale")
        edges = _spans(source)
        if edges is None:
            return skip("split_contour")
        rows = (np.arange(len(edges))+.5-len(edges)/2)*pixel
        valid = abs(rows) < sizes[v]/2-1
        # Limit the number of cuts for large source images, sampling original
        # pixel rows throughout the interior (the outer voxel may be bevelled).
        cuts = np.flatnonzero(valid)[::max(1, int(.25/pixel))]
        evidence[k] = ((u, v), rows[cuts], edges[cuts]*pixel)
        if v == 1:
            radius = _plan_radius(source, edges)
            if radius is None:
                return skip("non_round_plan")
            plans.append(radius)
        else:
            if (np.ptp(edges[valid], axis=1)*pixel < 4).any():
                return skip("thin_structure")
            # Keep ledges and narrow projecting flanges out of the smooth fit.
            if (abs(np.diff(edges[valid], n=2, axis=0)) > max(2, 1.5/pixel)).any():
                return skip("abrupt_profile")
            center, width, cap = _profile(edges, pixel, z, sizes[u]/2, sizes[v])
            profiles[u].append((center, width))
            flat |= cap

    (cx, ax), (cy, ay) = [np.mean(p, axis=0) for p in profiles]
    plan = np.mean(plans, axis=0)
    # Both elevations must support roughly the same taper and widest section.
    if np.max(abs(ax-ay)) > .25 or np.max(np.minimum(ax, ay)) < .90:
        return skip("inconsistent_profiles")
    area = .5*(ax+ay)
    # Hold the aspect ratio steady close to the tips where both widths vanish.
    stable = np.minimum(ax, ay) > .1
    ratio = np.interp(z, z[stable], ax[stable]/area[stable])
    rx, ry = sizes[0]*.5*np.sqrt(ratio), sizes[1]*.5*np.sqrt(2-ratio)

    def field(x, y, h):
        # Implicit form also permits a vertical correction at a rounded pole.
        a = (x-np.interp(h, z, cx))/np.interp(h, z, rx)
        b = (y-np.interp(h, z, cy))/np.interp(h, z, ry)
        angle = np.arctan2(b, a)*(256/np.pi) % 512
        radius = np.interp(angle, np.arange(513), plan)
        return (a*a+b*b)/radius**2 - np.interp(h, z, area)

    original = verts.astype(float)/voxel
    x, y, h = original.T
    d = .1
    gradient = np.column_stack((field(x+d, y, h)-field(x-d, y, h),
                                field(x, y+d, h)-field(x, y-d, h),
                                field(x, y, h+d)-field(x, y, h-d))) / (2*d)
    step = -field(x, y, h)/np.maximum(np.sum(gradient**2, axis=1), 1e-12)
    delta = step[:, None]*gradient
    for end, distance in zip(flat, (h+sizes[2]/2, sizes[2]/2-h)):
        if end:
            delta *= np.clip(distance-1, 0, 1)[:, None]
    lengths = np.linalg.norm(delta, axis=1)
    if np.quantile(lengths, .99) > 1.25:
        return skip("poor_surface_match")
    delta /= np.maximum(lengths[:, None], 1)
    candidate = original + delta
    # Isolated skinny quads may be unsafe even on a coherent sweep. Lock their
    # vertices, then check the neighbouring faces too before accepting any move.
    for _ in range(3):
        unsafe = _unsafe_faces(original, candidate, quads)
        if not unsafe.any():
            break
        candidate[quads[unsafe]] = original[quads[unsafe]]
    else:
        return skip("foldover_risk")
    # The closed mesh has one directed copy of each edge in either direction.
    a, b = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
    edges = np.column_stack((a[a < b], b[a < b]))
    before, after = np.array([[_edge_error(points, edges, *spec) for spec in evidence.values()]
                              for points in (original, candidate)])
    if not np.isfinite([before, after]).all() or (after > before).any() or after.mean() >= before.mean():
        return skip("no_contour_gain")
    lengths = np.linalg.norm(candidate-original, axis=1)
    report.update(applied=True, reason="accepted", movedVertices=int((lengths > 1e-6).sum()),
                  maxShiftVoxels=round(float(lengths.max()), 5),
                  contourErrorBeforeVoxels=round(float(before.mean()), 5),
                  contourErrorAfterVoxels=round(float(after.mean()), 5))
    return (candidate*voxel).astype(verts.dtype), report
