"""Multi-view (2 to 6 view) Voxel Space Carving + SDF Surface Nets 3D reconstruction engine.

Pure NumPy + SciPy + PIL implementation that carves an arbitrary-genus, multi-branch
3D volume from orthographic silhouette masks (front/-Y, back/+Y, right/+X, left/-X,
top/+Z, bottom/-Z), computes a smooth Signed Distance Field (SDF), and extracts a
watertight, outward-oriented, all-quad Surface Nets mesh ready for Blender import or
further quad topology optimization.

World coordinate convention (matching AssetStudio / Blender):
  +X = Right, -X = Left  (width  W)
  -Y = Front, +Y = Back  (length L / depth)
  +Z = Up,    -Z = Down  (height H)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter, label

from .fidelity import load_reference_views, load_view
from .surface_fit import fit_multiview_surface

CANONICAL_VIEWS = ("front", "back", "right", "left", "top", "bottom")
VIEW_ALIASES = {
    "front": "front",
    "back": "back",
    "rear": "back",
    "right": "right",
    "side": "right",
    "left": "left",
    "top": "top",
    "bottom": "bottom",
    "under": "bottom",
}


def _to_bool_mask(src: Any) -> np.ndarray:
    """Accept a boolean ndarray, PIL Image, or file path and return a clean 2D bool foreground mask."""
    if isinstance(src, np.ndarray):
        arr = np.asarray(src)
        if arr.ndim == 2:
            return arr.astype(bool)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                return arr[:, :, 3] > 127
            im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
            _, mask = load_view(im, is_ref=True)
            return mask.astype(bool)
        raise ValueError(f"Unsupported mask ndarray shape: {arr.shape}")
    if isinstance(src, Image.Image):
        if src.mode == "RGBA":
            alpha = np.asarray(src)[:, :, 3]
            if int((alpha < 250).sum()) > 16 and int((alpha > 127).sum()) > 16:
                return alpha > 127
        _, mask = load_view(src, is_ref=True)
        return mask.astype(bool)
    if isinstance(src, (str, Path)):
        p = Path(src).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Silhouette view image not found: {p}")
        with Image.open(p) as im:
            im.load()
            return _to_bool_mask(im)
    raise TypeError(f"Unsupported view input type: {type(src).__name__}")


def _bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Empty foreground silhouette mask")
    return float(xs.min()), float(xs.max()) + 1.0, float(ys.min()), float(ys.max()) + 1.0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(max(1, union))


def refine_orthographic_views(views: dict[str, tuple[np.ndarray, np.ndarray]]):
    """Recover slender, low-contrast attachments missed by island filtering.

    Only grow through actual foreground pixels on a uniform background. Require
    independent evidence for the same vertical extension in orthogonal cameras.
    """
    result = dict(views)
    proposals = {}
    for key in ("front", "back", "left", "right", "side"):
        if key not in views:
            continue
        rgb, mask = views[key]
        if not mask.any():
            continue
        x0, x1, y0, y1 = _bbox(mask)
        width, height = x1-x0, y1-y0
        if height < 4*width or height < 32:
            continue
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        matte = np.median(border, axis=0).astype(np.int16)
        if np.percentile(np.abs(border-matte), 95) > 4:
            continue
        fg = np.max(np.abs(rgb.astype(np.int16)-matte), axis=2) > 14
        labels, _ = label(fg | mask, structure=np.ones((3, 3)))
        counts = np.bincount(labels[mask])
        if counts.max() < .8*mask.sum():
            continue
        grown = mask | (labels == counts.argmax())
        left, right, top, bottom = _bbox(grown)
        if (right-left > 3*width or bottom-top > 1.75*height
                or grown.sum() > 3*mask.sum() or top <= 0 or bottom >= mask.shape[0]):
            continue
        growth = np.array([y0-top, bottom-y1])/height
        if growth.max() > .06:
            proposals[key] = (grown, growth)
    for key, (grown, growth) in proposals.items():
        for other, (_, second) in proposals.items():
            if (key in ("front", "back")) == (other in ("front", "back")):
                continue
            if np.all(np.abs(growth-second) < .075) and growth.argmax() == second.argmax():
                result[key] = views[key][0], grown
                break
    return result


def _round_sections(volume, samples):
    """Taper elliptical sections only if the plan and both elevations agree."""
    plan = samples.get("top", samples.get("bottom"))
    if (plan is None or not any(k in samples for k in ("front", "back"))
            or not any(k in samples for k in ("right", "left"))):
        return volume
    x, y = np.ogrid[:volume.shape[0], :volume.shape[1]]

    def ellipse(section):
        i, j = np.nonzero(section)
        if not len(i):
            return None
        w, d = np.ptp(i)+1, np.ptp(j)+1
        if min(w, d) < 6:
            return None
        u = (2*x-i.min()-i.max())/w
        v = (2*y-j.min()-j.max())/d
        return u*u+v*v <= 1

    model = ellipse(plan)
    if model is None or _iou(model, plan) < .93:
        return volume
    projected = volume.any(axis=2)
    rounded = volume.copy()
    for k in range(volume.shape[2]):
        section = volume[:, :, k]
        profile = ellipse(section)
        if profile is None or _iou(profile, section) < .73:
            continue
        inside = section & profile
        # Leave hollow, branching and very asymmetric cross sections alone.
        if (inside.sum() >= .94*profile.sum() and
                all(np.array_equal(inside.any(axis=a), section.any(axis=a)) for a in (0, 1))):
            rounded[:, :, k] = inside
    # Protect any protrusions visible in plan, such as a side-mounted knob.
    lost = projected & ~rounded.any(axis=2)
    if lost.any():
        # A top-view boundary pixel may have many valid heights. Keep it at
        # the widest supported section instead of creating a vertical ridge.
        k = (volume[lost]*volume.sum(axis=(0, 1))).argmax(axis=1)
        i, j = np.nonzero(lost)
        rounded[i, j, k] = True
    return rounded


def _resolve_crossings(sdf):
    """A checkerboard sign pattern on a grid face creates a four-way edge
    in Surface Nets. Repair the weakest local sample before mesh extraction.
    """
    inside = sdf < 0
    grid = np.arange(inside.size, dtype=np.int32).reshape(inside.shape)
    changes = 0
    for iteration in range(12):
        old_changes = changes
        for axis in range(3):
            cells = np.moveaxis(inside, axis, 0)
            a, b = cells[:, :-1, :-1], cells[:, 1:, :-1]
            c, d = cells[:, 1:, 1:], cells[:, :-1, 1:]
            bad = (a == c) & (b == d) & (a != b)
            if not bad.any():
                continue
            ids = np.moveaxis(grid, axis, 0)
            corners = np.stack((ids[:, :-1, :-1][bad], ids[:, 1:, :-1][bad],
                                ids[:, 1:, 1:][bad], ids[:, :-1, 1:][bad]), axis=1)
            # A local change should preserve the observed silhouette along each
            # axis. In the rare event of a cycle, allow only monotone removals.
            xyz = np.unravel_index(corners, inside.shape)
            active = inside.ravel()[corners]
            cost = np.abs(sdf.ravel()[corners])
            for i in range(3):
                count = inside.sum(axis=i)[tuple(xyz[j] for j in range(3) if i != j)]
                cost += (count == active)*4
            if iteration >= 4:
                cost[~active] = np.inf
            winners = np.unique(corners[np.arange(len(corners)), cost.argmin(axis=1)])
            inside.ravel()[winners] ^= True
            sdf.ravel()[winners] = np.where(inside.ravel()[winners], -.35, .35)
            changes += len(winners)
        if changes == old_changes:
            break
    return changes


def _recover_bridges(sampled, support, source):
    """Reconnect a downsampled rail along the shortest observed pixel path."""
    islands, n = label(sampled)
    if n < 2 or n > 16 or label(source, structure=np.ones((3, 3)))[1] != 1:
        return
    seed = np.argmax(np.bincount(islands.ravel())[1:])+1
    distance = np.full(sampled.shape, -1, dtype=int)
    visited = islands == seed
    distance[visited] = 0
    # Grow across supported cells only, never through empty background.
    for step in range(1, sum(sampled.shape)):
        wave = binary_dilation(visited) & ~visited & (support > 0)
        if not wave.any():
            break
        distance[wave] = step
        visited |= wave
        if visited[sampled].all():
            break
    for idx in range(1, n+1):
        if idx == seed:
            continue
        connected = (islands == idx) & visited
        if not connected.any():
            continue
        i, j = np.unravel_index(np.argmin(np.where(connected, distance, np.inf)), distance.shape)
        while distance[i, j] > 0:
            adjacent = ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
            i, j = max(((a, b) for a, b in adjacent if 0 <= a < len(sampled) and 0 <= b < sampled.shape[1]
                        and distance[a, b] == distance[i, j]-1), key=lambda p: support[p])
            if sampled[i, j]:
                break
            sampled[i, j] = True


def _sample_mask_2d(
    mask: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    ss: int = 2,
    cell: float = 1.0,
    preserve_thin: bool = False,
) -> np.ndarray:
    """Supersampled area sampling of a 2D boolean mask."""
    h, w = mask.shape
    if preserve_thin:
        ss = max(ss, 6)
    acc = np.zeros(np.broadcast(xs, ys).shape, dtype=np.float32)
    offs = (np.arange(ss) + 0.5) / ss - 0.5
    for oy in offs:
        for ox in offs:
            xi = np.floor(xs + ox * cell).astype(np.int64)
            yi = np.floor(ys + oy * cell).astype(np.int64)
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            v = np.zeros(acc.shape, dtype=bool)
            v[ok] = mask[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)][ok]
            acc += v
    fraction = acc / float(ss*ss)
    sampled = fraction >= .5
    if preserve_thin:
        # A one-pixel rail may straddle two cells and be rejected by both.
        # Recover only missing rows/columns or small interruptions, and only
        # where the source actually contributes at least a ninth of a cell.
        weak = fraction >= 1/9
        gaps = binary_closing(sampled, structure=np.ones((3, 3)))
        gaps |= ~sampled.any(axis=0, keepdims=True) | ~sampled.any(axis=1, keepdims=True)
        sampled |= gaps & weak
        _recover_bridges(sampled, fraction, mask)
    return sampled


def _solve_world_extents(
    masks: dict[str, np.ndarray],
    top_y_horiz: bool,
) -> tuple[float, float, float, dict[str, float], dict[str, tuple[float, float, float, float]]]:
    """Solve consistent (W, L, H) and per-view pixel scales via log-space least squares.

    Unknown vector: [lnW, lnL, lnH, ln s_v0, ln s_v1, ...], fixing the first view's scale s_v0 = 1.
    """
    view_names = list(masks.keys())
    bbs = {k: _bbox(masks[k]) for k in view_names}
    exts = {k: (bbs[k][1] - bbs[k][0], bbs[k][3] - bbs[k][2]) for k in view_names}

    # Map each view -> (horizontal world axis idx, vertical world axis idx) where 0=W(X), 1=L(Y), 2=H(Z)
    axis_map: dict[str, tuple[int, int]] = {
        "front": (0, 2),
        "back": (0, 2),
        "right": (1, 2),
        "left": (1, 2),
        "top": (1, 0) if top_y_horiz else (0, 1),
        "bottom": (1, 0) if top_y_horiz else (0, 1),
    }

    n_views = len(view_names)
    # Columns: [lnW, lnL, lnH, ln s_1, ..., ln s_{n-1}] (s_0 = 1 fixed gauge)
    n_vars = 3 + max(0, n_views - 1)
    rows: list[list[float]] = []
    rhs: list[float] = []
    seen_axes: set[int] = set()

    for idx, k in enumerate(view_names):
        ax_u, ax_v = axis_map[k]
        seen_axes.add(ax_u)
        seen_axes.add(ax_v)
        eu, ev = exts[k]
        for ax, val in ((ax_u, eu), (ax_v, ev)):
            row = [0.0] * n_vars
            row[ax] = 1.0
            if idx > 0:
                row[3 + idx - 1] = 1.0
            rows.append(row)
            rhs.append(math.log(max(1.0, val)))

    # If only 2 views leave an axis unobserved (rare), weakly tie it to mean of observed axes
    for ax in (0, 1, 2):
        if ax not in seen_axes:
            row = [0.0] * n_vars
            row[ax] = 1.0
            rows.append(row)
            rhs.append(math.log(max(1.0, float(np.mean([e[0] for e in exts.values()])))))

    sol, *_ = np.linalg.lstsq(np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64), rcond=None)
    W, L, H = float(math.exp(sol[0])), float(math.exp(sol[1])), float(math.exp(sol[2]))
    scales = {view_names[0]: 1.0}
    for idx in range(1, n_views):
        scales[view_names[idx]] = float(math.exp(sol[3 + idx - 1]))
    return W, L, H, scales, bbs


def _extract_surface_nets_quads(
    sdf: np.ndarray,
    origin: tuple[float, float, float],
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Dual Surface Nets extraction on a 3D SDF grid (sdf < 0 inside, >= 0 outside).

    Returns:
      verts: (N, 3) float32 world coordinates
      quads: (M, 4) int32 outward-oriented CCW quad vertex indices
    """
    nx, ny, nz = sdf.shape
    if nx < 4 or ny < 4 or nz < 4:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.int32)

    inside = sdf < 0.0
    # 8 corners of every cell (nx-1, ny-1, nz-1)
    c000 = inside[:-1, :-1, :-1]
    c100 = inside[1:, :-1, :-1]
    c010 = inside[:-1, 1:, :-1]
    c110 = inside[1:, 1:, :-1]
    c001 = inside[:-1, :-1, 1:]
    c101 = inside[1:, :-1, 1:]
    c011 = inside[:-1, 1:, 1:]
    c111 = inside[1:, 1:, 1:]

    any_in = c000 | c100 | c010 | c110 | c001 | c101 | c011 | c111
    all_in = c000 & c100 & c010 & c110 & c001 & c101 & c011 & c111
    active = any_in & (~all_in)

    act_idx = np.argwhere(active)  # (N, 3) -> (i, j, k)
    if len(act_idx) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.int32)

    # Map (i, j, k) -> vertex id
    cell_vid = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_vid[act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]] = np.arange(len(act_idx), dtype=np.int32)

    # Compute dual vertex position for each active cell as mean of SDF zero-crossings on its 12 edges
    ai, aj, ak = act_idx[:, 0], act_idx[:, 1], act_idx[:, 2]
    # 8 corner values of active cells
    vals = np.empty((len(act_idx), 8), dtype=np.float64)
    corner_offsets = (
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    )
    for ci, (di, dj, dk) in enumerate(corner_offsets):
        vals[:, ci] = sdf[ai + di, aj + dj, ak + dk]

    cube_edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),  # X edges
        (0, 2), (1, 3), (4, 6), (5, 7),  # Y edges
        (0, 4), (1, 5), (2, 6), (3, 7),  # Z edges
    )
    corners_local = np.asarray(corner_offsets, dtype=np.float64)
    pos_sum = np.zeros((len(act_idx), 3), dtype=np.float64)
    cross_cnt = np.zeros(len(act_idx), dtype=np.float64)

    for ea, eb in cube_edges:
        va = vals[:, ea]
        vb = vals[:, eb]
        cross = (va < 0.0) != (vb < 0.0)
        if not np.any(cross):
            continue
        denom = va[cross] - vb[cross]
        safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        t = np.clip(va[cross] / safe_denom, 0.0, 1.0)
        pa = corners_local[ea]
        pb = corners_local[eb]
        p = pa[None, :] + t[:, None] * (pb - pa)[None, :]
        pos_sum[cross] += p
        cross_cnt[cross] += 1.0

    local_pos = pos_sum / np.maximum(1.0, cross_cnt[:, None])
    grid_pos = act_idx.astype(np.float64) + local_pos
    ox, oy, oz = origin
    dx, dy, dz = spacing
    verts = np.empty((len(act_idx), 3), dtype=np.float32)
    verts[:, 0] = ox + grid_pos[:, 0] * dx
    verts[:, 1] = oy + grid_pos[:, 1] * dy
    verts[:, 2] = oz + grid_pos[:, 2] * dz

    quad_chunks: list[np.ndarray] = []

    # 1. X-directed sign-changing edges: (i, j, k) -> (i+1, j, k), j in [1..ny-2], k in [1..nz-2]
    in_a = inside[:-1, 1:-1, 1:-1]
    in_b = inside[1:, 1:-1, 1:-1]
    ex_pos = in_a & (~in_b)  # inside at i, outside at i+1 -> outward +X
    ex_neg = (~in_a) & in_b  # outside at i, inside at i+1 -> outward -X
    for mask_e, flip in ((ex_pos, False), (ex_neg, True)):
        ei, ej, ek = np.nonzero(mask_e)
        if len(ei) == 0:
            continue
        ej = ej + 1
        ek = ek + 1
        q = np.stack(
            (
                cell_vid[ei, ej - 1, ek - 1],
                cell_vid[ei, ej, ek - 1],
                cell_vid[ei, ej, ek],
                cell_vid[ei, ej - 1, ek],
            ),
            axis=1,
        )
        if flip:
            q = q[:, [0, 3, 2, 1]]
        quad_chunks.append(q)

    # 2. Y-directed sign-changing edges: (i, j, k) -> (i, j+1, k), i in [1..nx-2], k in [1..nz-2]
    in_a = inside[1:-1, :-1, 1:-1]
    in_b = inside[1:-1, 1:, 1:-1]
    ey_pos = in_a & (~in_b)  # outward +Y
    ey_neg = (~in_a) & in_b  # outward -Y
    for mask_e, flip in ((ey_pos, False), (ey_neg, True)):
        ei, ej, ek = np.nonzero(mask_e)
        if len(ei) == 0:
            continue
        ei = ei + 1
        ek = ek + 1
        q = np.stack(
            (
                cell_vid[ei - 1, ej, ek - 1],
                cell_vid[ei - 1, ej, ek],
                cell_vid[ei, ej, ek],
                cell_vid[ei, ej, ek - 1],
            ),
            axis=1,
        )
        if flip:
            q = q[:, [0, 3, 2, 1]]
        quad_chunks.append(q)

    # 3. Z-directed sign-changing edges: (i, j, k) -> (i, j, k+1), i in [1..nx-2], j in [1..ny-2]
    in_a = inside[1:-1, 1:-1, :-1]
    in_b = inside[1:-1, 1:-1, 1:]
    ez_pos = in_a & (~in_b)  # outward +Z
    ez_neg = (~in_a) & in_b  # outward -Z
    for mask_e, flip in ((ez_pos, False), (ez_neg, True)):
        ei, ej, ek = np.nonzero(mask_e)
        if len(ei) == 0:
            continue
        ei = ei + 1
        ej = ej + 1
        q = np.stack(
            (
                cell_vid[ei - 1, ej - 1, ek],
                cell_vid[ei, ej - 1, ek],
                cell_vid[ei, ej, ek],
                cell_vid[ei - 1, ej, ek],
            ),
            axis=1,
        )
        if flip:
            q = q[:, [0, 3, 2, 1]]
        quad_chunks.append(q)

    if not quad_chunks:
        return verts, np.zeros((0, 4), dtype=np.int32)
    quads = np.concatenate(quad_chunks, axis=0).astype(np.int32)
    valid = np.all(quads >= 0, axis=1)
    return verts, quads[valid]


def _taubin_smooth_quads(
    verts: np.ndarray,
    quads: np.ndarray,
    iterations: int = 3,
    lam: float = 0.35,
    mu: float = -0.36,
) -> np.ndarray:
    """Volume-preserving Taubin smoothing on a quad mesh to remove residual voxel staircasing."""
    if iterations <= 0 or len(verts) == 0 or len(quads) == 0:
        return verts
    n = len(verts)
    e0 = quads[:, [0, 1, 2, 3]].ravel()
    e1 = quads[:, [1, 2, 3, 0]].ravel()
    src = np.concatenate((e0, e1))
    dst = np.concatenate((e1, e0))
    deg = np.bincount(src, minlength=n).astype(np.float64)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)

    v = verts.astype(np.float64).copy()
    for _ in range(int(iterations)):
        for weight in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            avg = acc * inv_deg[:, None]
            v = v + weight * (avg - v)
    return v.astype(np.float32)


def carve_multiview_voxel_mesh(
    views: dict[str, Any] | None = None,
    *,
    ref_4view_path: str | Path | None = None,
    quadrants: dict[str, list[int]] | None = None,
    resolution: int = 96,
    target_extent: float = 2.0,
    z_origin: float = 0.0,
    sdf_smooth_sigma: float = 0.85,
    taubin_iters: int | None = None,
    top_orientation: str = "auto",
    prefer_sheet_axes: bool = False,
    refine_shape: bool = False,
    refine_regions=(),
    resolve_supports: bool = False,
    part_views=None,
    fill_2d_holes: bool = False,
    out_npz_path: str | Path | None = None,
) -> dict[str, Any]:
    """Carve a 3D multi-branch watertight all-quad mesh from 2..6 orthographic views.

    Args:
      views: Optional dict mapping view names (`front`, `back`, `right`/`side`, `left`,
             `top`, `bottom`) to image paths, PIL images, or 2D bool masks.
      ref_4view_path: Optional path to a standard 4-view turnaround sheet (`top`, `side`, `front`).
                      Used when `views` is omitted or merged with explicit `views`.
      quadrants: Optional quadrant boxes for `ref_4view_path`.
      resolution: Voxel resolution along the longest world dimension (32..192).
      target_extent: World-unit size of the longest dimension (X, Y, or Z) in output mesh.
      z_origin: World Z coordinate of the mesh's bottom (min Z = z_origin).
      sdf_smooth_sigma: Gaussian smoothing sigma (in voxels) on the 3D SDF before Surface Nets.
      taubin_iters: Number of volume-preserving Taubin smoothing passes on extracted quad mesh.
      top_orientation: `"auto"`, `"x_horiz"` (top image horizontal = X width, standard 6-view),
                       or `"y_horiz"` (top image horizontal = Y length, standard 4-view sheet).
      fill_2d_holes: Whether to fill interior holes in 2D silhouette masks before carving.
      refine_shape: Recover supported thin details, round plan-confirmed sections,
                    resolve ambiguous crossings, and fit the mesh to source contours.
      out_npz_path: Optional path to write `verts` & `quads` `.npz` for direct Blender loading.
    """
    raw_masks: dict[str, np.ndarray] = {}
    from_4view = False

    if ref_4view_path:
        loaded = load_reference_views(ref_4view_path, quadrants=quadrants)
        if refine_shape:
            loaded = refine_orthographic_views(loaded)
        for k in ("top", "side", "front"):
            if k in loaded:
                canon = VIEW_ALIASES[k]
                raw_masks[canon] = loaded[k][1].astype(bool)
        from_4view = True

    if views:
        for raw_k, val in views.items():
            key_l = str(raw_k).strip().lower()
            if key_l not in VIEW_ALIASES:
                raise ValueError(f"Unsupported view name '{raw_k}'; expected one of {sorted(VIEW_ALIASES)}")
            raw_masks[VIEW_ALIASES[key_l]] = _to_bool_mask(val)

    if len(raw_masks) < 2:
        raise ValueError(f"Voxel space carving requires at least 2 views, got {len(raw_masks)}")

    masks: dict[str, np.ndarray] = {}
    for k, m in raw_masks.items():
        if int(m.sum()) < 16:
            raise ValueError(f"View '{k}' has fewer than 16 foreground pixels")
        masks[k] = binary_fill_holes(m) if fill_2d_holes else m

    res = max(24, min(192, int(resolution)))
    if top_orientation == "y_horiz":
        orient_candidates = [True]
    elif top_orientation == "x_horiz":
        orient_candidates = [False]
    else:
        orient_candidates = [True, False] if (from_4view and not views) or prefer_sheet_axes else [False, True]
        if "top" not in masks and "bottom" not in masks:
            orient_candidates = [False]

    def _carve_candidate(top_y_horiz: bool, flip_top_u: bool = False, flip_top_v: bool = False):
        W, L, H, scales, bbs = _solve_world_extents(masks, top_y_horiz=top_y_horiz)
        max_dim = max(W, L, H, 1e-6)
        vox = max_dim / float(res)
        pad_cells = 3  # Guaranteed empty border so SDF isosurface never clips grid boundary
        nx = max(6, int(math.ceil(W / vox))) + 2 * pad_cells
        ny = max(6, int(math.ceil(L / vox))) + 2 * pad_cells
        nz = max(6, int(math.ceil(H / vox))) + 2 * pad_cells

        xc = (np.arange(nx, dtype=np.float64) + 0.5 - nx / 2.0) * vox
        yc = (np.arange(ny, dtype=np.float64) + 0.5 - ny / 2.0) * vox
        zc = (np.arange(nz, dtype=np.float64) + 0.5 - nz / 2.0) * vox

        def _ctr(k: str) -> tuple[float, float]:
            x0, x1, y0, y1 = bbs[k]
            return 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        V = np.ones((nx, ny, nz), dtype=bool)
        # Keep 2-voxel empty shell around boundary
        V[:2, :, :] = V[-2:, :, :] = False
        V[:, :2, :] = V[:, -2:, :] = False
        V[:, :, :2] = V[:, :, -2:] = False

        sampled_2d: dict[str, np.ndarray] = {}
        preserve_thin = refine_shape and max_dim > 4*float(np.median((W, L, H)))

        def sample(m, u, v, cell):
            return _sample_mask_2d(m, u, v, cell=cell, preserve_thin=preserve_thin)

        for k, m in masks.items():
            cx, cy = _ctr(k)
            s = scales[k]
            cell_px = vox * s
            if k == "front":
                # Camera at -Y looking +Y: u = +X, v_down = -Z -> shape (nx, nz)
                g = sample(m, cx + xc[:, None] * s, cy - zc[None, :] * s, cell=cell_px)
                V &= g[:, None, :]
                sampled_2d[k] = g
            elif k == "back":
                # Camera at +Y looking -Y: u = -X, v_down = -Z -> shape (nx, nz)
                g = sample(m, cx - xc[:, None] * s, cy - zc[None, :] * s, cell=cell_px)
                V &= g[:, None, :]
                sampled_2d[k] = g
            elif k == "right":
                # Camera at +X looking -X: u = +Y, v_down = -Z -> shape (ny, nz)
                g = sample(m, cx + yc[:, None] * s, cy - zc[None, :] * s, cell=cell_px)
                V &= g[None, :, :]
                sampled_2d[k] = g
            elif k == "left":
                # Camera at -X looking +X: u = -Y, v_down = -Z -> shape (ny, nz)
                g = sample(m, cx - yc[:, None] * s, cy - zc[None, :] * s, cell=cell_px)
                V &= g[None, :, :]
                sampled_2d[k] = g
            elif k == "top":
                su = -1.0 if flip_top_u else 1.0
                sv = -1.0 if flip_top_v else 1.0
                if top_y_horiz:
                    # 4-view sheet convention: u = +Y, v = +X -> shape (nx, ny)
                    g = sample(m, cx + su * yc[None, :] * s, cy + sv * xc[:, None] * s, cell=cell_px)
                else:
                    # 6-view standard top: u = +X, v_down = -Y (back at top of image, front at bottom)
                    g = sample(m, cx + su * xc[:, None] * s, cy - sv * yc[None, :] * s, cell=cell_px)
                V &= g[:, :, None]
                sampled_2d[k] = g
            elif k == "bottom":
                su = -1.0 if flip_top_u else 1.0
                sv = -1.0 if flip_top_v else 1.0
                if top_y_horiz:
                    g = sample(m, cx + su * yc[None, :] * s, cy - sv * xc[:, None] * s, cell=cell_px)
                else:
                    # Camera at -Z looking +Z: u = +X, v_down = +Y (front at top, back at bottom)
                    g = sample(m, cx + su * xc[:, None] * s, cy + sv * yc[None, :] * s, cell=cell_px)
                V &= g[:, :, None]
                sampled_2d[k] = g

        # Measure re-projection IoU for each supplied view
        ious: dict[str, float] = {}
        for k, g in sampled_2d.items():
            if k in ("front", "back"):
                proj = V.any(axis=1)
            elif k in ("right", "left"):
                proj = V.any(axis=0)
            else:
                proj = V.any(axis=2)
            ious[k] = _iou(g, proj)
        mean_iou = float(np.mean(list(ious.values())))
        return {
            "V": V,
            "samples": sampled_2d,
            "ious": ious,
            "mean_iou": mean_iou,
            "dims": (W, L, H),
            "vox": vox,
            "coords": (xc, yc, zc),
            "top_y_horiz": top_y_horiz,
            "flip_top": (flip_top_u, flip_top_v),
            "scales": scales,
            "bbs": bbs,
        }

    best: dict[str, Any] | None = None
    has_tb = ("top" in masks) or ("bottom" in masks)
    flip_opts = [(False, False), (True, False), (False, True), (True, True)] if (has_tb and top_orientation == "auto") else [(False, False)]
    for top_yh in orient_candidates:
        for fu, fv in flip_opts:
            cand = _carve_candidate(top_yh, fu, fv)
            if best is None or cand["mean_iou"] > best["mean_iou"] + 1e-6:
                best = cand
    assert best is not None

    V = best["V"]
    if refine_shape and resolve_supports:
        from .volume_support import refine_supports
        V, supports = refine_supports(V, best["samples"])
    chunks = None
    split = None
    part_report = None
    if refine_shape and part_views and V.any():
        from .volume_parts import extract_parts
        split, part_report = extract_parts(V, part_views, best, refine_regions)
    if split is not None:
        verts, quads, chunks, V = split
        vox = float(best["vox"])
        filled_voxels = int(V.sum())
        surface_fit = {"method": "partitioned_surface_nets", "applied": True}
        if resolve_supports:
            surface_fit["supports"] = supports
    else:
        if refine_shape:
            V = _round_sections(V, best["samples"])
        filled_voxels = int(V.sum())
        if filled_voxels == 0:
            raise ValueError("Multi-view silhouette intersection is empty; views do not overlap consistently")

        # Compute Signed Distance Field: negative inside, positive outside
        dist_out = distance_transform_edt(~V)
        dist_in = distance_transform_edt(V)
        sdf = dist_out - dist_in
        sigma = max(0.0, float(sdf_smooth_sigma))
        if sigma > 1e-4:
            sdf = gaussian_filter(sdf, sigma=sigma)
            # Re-enforce positive outer shell so surface stays strictly closed inside grid
            sdf[0, :, :] = np.maximum(sdf[0, :, :], 1.0)
            sdf[-1, :, :] = np.maximum(sdf[-1, :, :], 1.0)
            sdf[:, 0, :] = np.maximum(sdf[:, 0, :], 1.0)
            sdf[:, -1, :] = np.maximum(sdf[:, -1, :], 1.0)
            sdf[:, :, 0] = np.maximum(sdf[:, :, 0], 1.0)
            sdf[:, :, -1] = np.maximum(sdf[:, :, -1], 1.0)

        if refine_shape:
            _resolve_crossings(sdf)
            # Score the repaired field, not the unprocessed silhouette intersection.
            field = sdf < 0
            filled_voxels = int(field.sum())
            for k, sample in best["samples"].items():
                axis = 1 if k in ("front", "back") else 0 if k in ("right", "left") else 2
                best["ious"][k] = _iou(sample, field.any(axis=axis))
            best["mean_iou"] = float(np.mean(list(best["ious"].values())))
        xc, yc, zc = best["coords"]
        vox = float(best["vox"])
        verts, quads = _extract_surface_nets_quads(
            sdf,
            origin=(float(xc[0]), float(yc[0]), float(zc[0])),
            spacing=(vox, vox, vox),
        )
        if len(verts) == 0 or len(quads) == 0:
            raise ValueError("Surface Nets extracted an empty mesh from carved SDF")

        eff_taubin = (0 if sigma <= 1e-4 else 3) if taubin_iters is None else int(taubin_iters)
        raw = verts.copy() if refine_regions else None
        if eff_taubin > 0:
            verts = _taubin_smooth_quads(verts, quads, iterations=eff_taubin)

        if refine_shape:
            verts, surface_fit = fit_multiview_surface(verts, quads, masks, best)
            if resolve_supports:
                surface_fit["supports"] = supports
            if refine_regions and not surface_fit.get("applied"):
                from .local_detail import restore_corners
                verts, count = restore_corners(verts, raw, quads, best, refine_regions)
                surface_fit["localVertices"] = count
    if part_report is not None:
        surface_fit["partition"] = part_report

    # Normalize to requested world target_extent and ground min Z at z_origin
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = vmax - vmin
    longest = float(max(span.max(), 1e-6))
    scale_world = float(target_extent) / longest
    center_xy = 0.5 * (vmin[:2] + vmax[:2])
    verts[:, 0] = (verts[:, 0] - center_xy[0]) * scale_world
    verts[:, 1] = (verts[:, 1] - center_xy[1]) * scale_world
    verts[:, 2] = (verts[:, 2] - vmin[2]) * scale_world + float(z_origin)

    w_min = verts.min(axis=0)
    w_max = verts.max(axis=0)
    w_size = w_max - w_min
    if chunks:
        from .volume_parts import set_pivots
        set_pivots(verts, chunks, part_report, z_origin, np.r_[center_xy, vmin[2]], scale_world)

    # Verify closed manifold edge-incidence (every undirected quad edge used exactly twice)
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges_sorted = np.sort(edges, axis=1)
    _, edge_counts = np.unique(edges_sorted, axis=0, return_counts=True)
    non_manifold_edges = int(np.sum(edge_counts != 2))

    npz_written = None
    if out_npz_path is not None:
        p = Path(out_npz_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            verts=verts.astype(np.float32),
            quads=quads.astype(np.int32),
        )
        npz_written = str(p)

    return {
        "ok": True,
        "viewsUsed": sorted(masks.keys()),
        "viewCount": len(masks),
        "resolution": res,
        "gridShape": [int(d) for d in V.shape],
        "filledVoxels": filled_voxels,
        **({"surfaceFit": surface_fit} if refine_shape else {}),
        "vertexCount": int(len(verts)),
        "quadCount": int(len(quads)),
        "quadRatio": 1.0,
        "nonManifoldEdges": non_manifold_edges,
        "isWatertight": non_manifold_edges == 0,
        "meanSilhouetteIoU": round(best["mean_iou"] * 100.0, 2),
        "perViewIoU": {k: round(v * 100.0, 2) for k, v in best["ious"].items()},
        "topOrientation": "y_horiz" if best["top_y_horiz"] else "x_horiz",
        "bounds": {
            "min": [round(float(x), 4) for x in w_min],
            "max": [round(float(x), 4) for x in w_max],
            "size": [round(float(x), 4) for x in w_size],
        },
        "npzPath": npz_written,
        "_verts": verts,
        **({"_parts": chunks} if chunks else {}),
        "_quads": quads,
        "_projection": {
            "scales": best["scales"], "bbs": best["bbs"], "flip_top": best["flip_top"],
            "scale_world": scale_world, "voxel_world": float(vox * scale_world),
            "origin": [float(center_xy[0]), float(center_xy[1]), float(vmin[2])],
            "z_origin": float(z_origin),
        },
    }
