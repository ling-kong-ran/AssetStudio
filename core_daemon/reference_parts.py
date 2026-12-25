"""Measure 4-view reference sheets into 3D part boxes, colors, and simplified world-unit outlines.

Pure NumPy + Pillow (+ optional SciPy via ``fidelity``). Never hardcodes object categories
or templates: every measurement is derived solely from the foreground masks and colors of the
three orthographic views (top / side / front) aligned with ``fidelity.hull_alignment``.

World coordinate convention (matching Blender cameras and ``voxel_carving``):
  X: width  (centered at 0)
  Y: length (centered at 0)
  Z: height (bottom grounded at 0)

View image axes (matching ``fidelity.AXES_LEGEND``):
  top:   u = +Y, v = +X   -> world outline coordinates [x, y]
  side:  u = +Y, v = -Z   -> world outline coordinates [y, z]
  front: u = +X, v = -Z   -> world outline coordinates [x, z]
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from . import fidelity as _fid
from .part_candidates import paired_candidates

ORTHO_VIEWS = ("top", "side", "front")
AXES_SPEC = {
    "top": "u=+Y, v=+X",
    "side": "u=+Y, v=-Z",
    "front": "u=+X, v=-Z",
}
OUTLINE_COORDS = {
    "top": ["x", "y"],
    "side": ["y", "z"],
    "front": ["x", "z"],
}


# ---------------------------------------------------------------------------
# Coordinate frame & transforms
# ---------------------------------------------------------------------------

class _ReferenceFrame:
    """Unified pixel <-> world coordinate mapping derived directly from ``fidelity.hull_alignment``."""

    def __init__(
        self,
        masks: dict[str, np.ndarray],
        align: dict[str, Any],
        target_length: float | None,
    ) -> None:
        self.units = "m" if target_length is not None else "working"
        self.longest = float(target_length) if target_length is not None else 2.0
        L, W, H = align["dims"]
        raw_longest = max(float(L), float(W), float(H), 1e-6)
        self.world_per_px = self.longest / raw_longest
        self.W = float(W) * self.world_per_px
        self.L = float(L) * self.world_per_px
        self.H = float(H) * self.world_per_px
        self.raw_H = float(H)
        self.scale = dict(align["scale"])
        self.flip_l = bool(align["flip"][0])
        self.flip_w = bool(align["flip"][1])
        self.d_l, self.d_w, self.d_h = (float(v) for v in align["shift"])
        self.centers: dict[str, tuple[float, float]] = {}
        for k in ORTHO_VIEWS:
            x0, x1, y0, y1 = _fid._bbox(masks[k])
            self.centers[k] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    def px_to_world_2d(self, view: str, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert image pixel coordinates (px=col, py=row) into the view's world axis pair:
        top -> (x, y), side -> (y, z), front -> (x, z).
        """
        cx, cy = self.centers[view]
        s = float(self.scale[view])
        wp = self.world_per_px
        if view == "top":
            sl = -1.0 if self.flip_l else 1.0
            sw = -1.0 if self.flip_w else 1.0
            y_raw = sl * (px - cx) / s - self.d_l
            x_raw = sw * (py - cy) / s - self.d_w
            return x_raw * wp, y_raw * wp
        if view == "side":
            y_raw = (px - cx) / s
            z_raw = -(py - cy) / s
            return y_raw * wp, (z_raw + 0.5 * self.raw_H) * wp
        if view == "front":
            x_raw = (px - cx) / s
            z_raw = -(py - cy) / s - self.d_h
            return x_raw * wp, (z_raw + 0.5 * self.raw_H) * wp
        raise ValueError(f"Unsupported orthographic view: {view!r}")

    def world_2d_to_px(self, view: str, a: float, b: float) -> tuple[float, float]:
        """Inverse of ``px_to_world_2d``: map one world 2D point to image pixel (px, py)."""
        cx, cy = self.centers[view]
        s = float(self.scale[view])
        wp = self.world_per_px
        if view == "top":
            x_raw, y_raw = a / wp, b / wp
            sl = -1.0 if self.flip_l else 1.0
            sw = -1.0 if self.flip_w else 1.0
            px = cx + sl * (y_raw + self.d_l) * s
            py = cy + sw * (x_raw + self.d_w) * s
            return float(px), float(py)
        if view == "side":
            y_raw, z_raw = a / wp, b / wp - 0.5 * self.raw_H
            px = cx + y_raw * s
            py = cy - z_raw * s
            return float(px), float(py)
        if view == "front":
            x_raw, z_raw = a / wp, b / wp - 0.5 * self.raw_H
            px = cx + x_raw * s
            py = cy - (z_raw + self.d_h) * s
            return float(px), float(py)
        raise ValueError(f"Unsupported orthographic view: {view!r}")

    def mirror_mask_x(self, view: str, mask: np.ndarray) -> np.ndarray:
        """Mirror a boolean mask across world X=0 in ``top`` or ``front`` view."""
        h, w = mask.shape
        if view == "top":
            # World X = 0 corresponds to py = cy + sw * d_w * s
            cx, cy = self.centers["top"]
            sw = -1.0 if self.flip_w else 1.0
            y_axis = cy + sw * self.d_w * float(self.scale["top"])
            rows = np.arange(h, dtype=np.float64)
            src_r = np.rint(2.0 * y_axis - 1.0 - rows).astype(np.int64)
            ok = (src_r >= 0) & (src_r < h)
            out = np.zeros_like(mask)
            out[ok, :] = mask[src_r[ok], :]
            return out
        if view == "front":
            # World X = 0 corresponds to px = cx_front
            cx, _ = self.centers["front"]
            cols = np.arange(w, dtype=np.float64)
            src_c = np.rint(2.0 * cx - 1.0 - cols).astype(np.int64)
            ok = (src_c >= 0) & (src_c < w)
            out = np.zeros_like(mask)
            out[:, ok] = mask[:, src_c[ok]]
            return out
        raise ValueError(f"X-mirroring only defined for top/front, got {view!r}")


# ---------------------------------------------------------------------------
# Contour extraction & Douglas-Peucker simplification
# ---------------------------------------------------------------------------

def _trace_outer_contour_px(mask: np.ndarray) -> np.ndarray:
    """Extract the longest closed outer boundary loop of a boolean mask as pixel-corner coords (N, 2) [px, py]."""
    if not mask.any():
        return np.zeros((0, 2), dtype=np.float64)
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    # Build directed grid edges keeping foreground on the left.
    # Coordinate (c, r) in padded space maps back to (c - 1, r - 1) in original image coords.
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add_edges(rs: np.ndarray, cs: np.ndarray, dx0: int, dy0: int, dx1: int, dy1: int) -> None:
        for r, c in zip(rs.tolist(), cs.tolist()):
            u = (c + dx0, r + dy0)
            v = (c + dx1, r + dy1)
            edges.setdefault(u, []).append(v)

    # Top boundary (fg at r,c; bg at r-1,c): edge (c+1, r) -> (c, r)
    rs, cs = np.nonzero(padded[1:-1, 1:-1] & ~padded[:-2, 1:-1])
    _add_edges(rs + 1, cs + 1, 1, 0, 0, 0)
    # Bottom boundary (fg at r,c; bg at r+1,c): edge (c, r+1) -> (c+1, r+1)
    rs, cs = np.nonzero(padded[1:-1, 1:-1] & ~padded[2:, 1:-1])
    _add_edges(rs + 1, cs + 1, 0, 1, 1, 1)
    # Left boundary (fg at r,c; bg at r,c-1): edge (c, r) -> (c, r+1)
    rs, cs = np.nonzero(padded[1:-1, 1:-1] & ~padded[1:-1, :-2])
    _add_edges(rs + 1, cs + 1, 0, 0, 0, 1)
    # Right boundary (fg at r,c; bg at r,c+1): edge (c+1, r+1) -> (c+1, r)
    rs, cs = np.nonzero(padded[1:-1, 1:-1] & ~padded[1:-1, 2:])
    _add_edges(rs + 1, cs + 1, 1, 1, 1, 0)

    if not edges:
        return np.zeros((0, 2), dtype=np.float64)

    # Trace closed loops; at saddle vertices pick the right-hand turn to stay non-crossing.
    best_loop: list[tuple[int, int]] = []
    while edges:
        start = next(iter(edges))
        nxt_list = edges[start]
        nxt = nxt_list.pop()
        if not nxt_list:
            del edges[start]
        loop = [start]
        prev = start
        curr = nxt
        while curr != start and curr in edges:
            loop.append(curr)
            cands = edges[curr]
            if len(cands) == 1:
                chosen = cands.pop()
                del edges[curr]
            else:
                dx = curr[0] - prev[0]
                dy = curr[1] - prev[1]
                # Prefer turning right: (dx, dy) -> (-dy, dx) in image coords (y down)
                # Right-turn priority order: right, straight, left
                pref = [(-dy, dx), (dx, dy), (dy, -dx)]
                pick_idx = 0
                for target_dir in pref:
                    found = False
                    for i, cand in enumerate(cands):
                        if (cand[0] - curr[0], cand[1] - curr[1]) == target_dir:
                            pick_idx = i
                            found = True
                            break
                    if found:
                        break
                chosen = cands.pop(pick_idx)
                if not cands:
                    del edges[curr]
            prev, curr = curr, chosen
        if len(loop) > len(best_loop):
            best_loop = loop

    if len(best_loop) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(best_loop, dtype=np.float64) - 1.0  # remove padding offset
    return arr


def _rdp_open(pts: np.ndarray, eps: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification on an open polyline (N, 2)."""
    n = len(pts)
    if n <= 2:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0, p1 = pts[i0], pts[i1]
        seg = p1 - p0
        seg_len2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        sub = pts[i0 + 1 : i1]
        if seg_len2 <= 1e-18:
            d = np.hypot(sub[:, 0] - p0[0], sub[:, 1] - p0[1])
        else:
            cross = np.abs(seg[0] * (sub[:, 1] - p0[1]) - seg[1] * (sub[:, 0] - p0[0]))
            d = cross / math.sqrt(seg_len2)
        idx_rel = int(np.argmax(d))
        if float(d[idx_rel]) > eps:
            split = i0 + 1 + idx_rel
            keep[split] = True
            stack.append((i0, split))
            stack.append((split, i1))
    return pts[keep]


def _simplify_closed_polygon(pts: np.ndarray, eps: float) -> list[list[float]]:
    """Simplify a closed 2D polygon via Douglas-Peucker, preserving crisp corners."""
    if len(pts) < 3:
        return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts]
    # Pick a guaranteed extreme vertex (e.g. min x then min y) so rectangles start at a true corner
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    i0 = int(order[0])
    rolled = np.roll(pts, -i0, axis=0)
    # Split at vertex farthest from rolled[0]
    dists = np.hypot(rolled[:, 0] - rolled[0, 0], rolled[:, 1] - rolled[0, 1])
    i_far = int(np.argmax(dists))
    if i_far <= 0 or i_far >= len(rolled) - 1:
        closed = np.vstack([rolled, rolled[0:1]])
        simp = _rdp_open(closed, eps)[:-1]
    else:
        part1 = _rdp_open(rolled[: i_far + 1], eps)
        part2 = _rdp_open(np.vstack([rolled[i_far:], rolled[0:1]]), eps)
        simp = np.vstack([part1[:-1], part2[:-1]])
    # Drop nearly collinear vertices if simplification left extra seam vertices
    if len(simp) > 3:
        cleaned: list[np.ndarray] = []
        m = len(simp)
        for i in range(m):
            a = simp[(i - 1) % m]
            b = simp[i]
            c = simp[(i + 1) % m]
            ab = c - a
            ab_len = float(np.hypot(ab[0], ab[1]))
            if ab_len > 1e-12:
                dist = abs(ab[0] * (b[1] - a[1]) - ab[1] * (b[0] - a[0])) / ab_len
                if dist <= eps * 0.5 and len(simp) - (i - len(cleaned)) > 3:
                    continue
            cleaned.append(b)
        if len(cleaned) >= 3:
            simp = np.asarray(cleaned, dtype=np.float64)
    return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in simp]


def _extract_outline_world(mask: np.ndarray, frame: _ReferenceFrame, view: str, eps: float) -> list[list[float]]:
    contour_px = _trace_outer_contour_px(mask)
    if len(contour_px) < 3:
        return []
    wa, wb = frame.px_to_world_2d(view, contour_px[:, 0], contour_px[:, 1])
    pts = np.stack([wa, wb], axis=1)
    # Ensure consistent CCW winding in world 2D coordinates (signed area > 0)
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0.0:
        pts = pts[::-1]
    return _simplify_closed_polygon(pts, eps)


def _outline01(mask: np.ndarray, transpose: bool) -> list[list[float]]:
    """Unit top [X, Y] or side [Y, Z] paint outline on a canonical foreground crop."""
    pts = _trace_outer_contour_px(mask) / np.array(mask.shape[::-1])
    if transpose:
        pts = pts[:, ::-1]
    x, y = pts.T
    if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0:
        pts = pts[::-1]
    return _simplify_closed_polygon(pts, .005)


# ---------------------------------------------------------------------------
# Color clustering in Lab space (with stroke exclusion & automatic k selection)
# ---------------------------------------------------------------------------

def _kmeans_lab(samples: np.ndarray, k: int, max_iter: int = 25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means++ in Lab space on ``samples`` (N, 3)."""
    rng = np.random.default_rng(seed)
    n = len(samples)
    centroids = np.empty((k, 3), dtype=np.float32)
    # Pick first center closest to median for stability, then farthest/probabilistic k-means++
    med = np.median(samples, axis=0)
    first_idx = int(np.argmin(((samples - med) ** 2).sum(axis=1)))
    centroids[0] = samples[first_idx]
    min_d2 = ((samples - centroids[0]) ** 2).sum(axis=1)
    for ci in range(1, k):
        total = float(min_d2.sum())
        if total <= 1e-9:
            centroids[ci] = samples[int(rng.integers(0, n))]
        else:
            # Deterministic farthest-point seeding avoids random local optima on crisp synthetic/concept colors
            next_idx = int(np.argmax(min_d2))
            centroids[ci] = samples[next_idx]
        d2 = ((samples - centroids[ci]) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        # (N, K) squared distances
        d2 = ((samples[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            sel = samples[labels == ci]
            if len(sel) > 0:
                centroids[ci] = sel.mean(axis=0)
    return labels, centroids


def _silhouette_score(samples: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Mean silhouette coefficient on a small subsample (N <= 360)."""
    n = len(samples)
    if n < k + 1 or k < 2:
        return -1.0
    counts = np.bincount(labels, minlength=k)
    if np.any(counts < 2):
        return -1.0
    # Pairwise Euclidean distance matrix (N, N)
    diff = samples[:, None, :] - samples[None, :, :]
    dist = np.sqrt(np.maximum((diff * diff).sum(axis=2), 0.0))
    s_vals = np.empty(n, dtype=np.float32)
    for i in range(n):
        li = labels[i]
        same = labels == li
        a = float(dist[i, same].sum()) / max(1, int(same.sum()) - 1)
        b = 1e9
        for cj in range(k):
            if cj == li:
                continue
            other = labels == cj
            val = float(dist[i, other].mean())
            if val < b:
                b = val
        denom = max(a, b, 1e-6)
        s_vals[i] = (b - a) / denom
    return float(s_vals.mean())


def _segment_view_regions(
    rgb: np.ndarray,
    mask: np.ndarray,
    frame: _ReferenceFrame,
    view: str,
    dp_eps: float,
) -> list[dict[str, Any]]:
    """Cluster foreground colors in Lab space (auto k in 2..8, falling back to 1 for monochrome)
    and extract connected regions >= 0.3% of foreground area.
    """
    fg_area = int(mask.sum())
    if fg_area < 16:
        return []
    min_px = max(4, int(round(0.003 * fg_area)))
    lab = _fid._srgb_to_lab(rgb)
    # Exclude thin ink outlines & hatching (~4 px wide) per FIDELITY.md
    strokes = _fid._thin_strokes(lab, r=2, delta=10.0) & mask
    clean = mask & ~strokes
    if int(clean.sum()) < max(16, int(0.4 * fg_area)):
        clean = mask

    # Shrink 1px border from anti-aliased silhouettes when estimating palette
    interior = _fid._erode(clean, 1)
    sample_mask = interior if int(interior.sum()) >= max(32, int(0.3 * fg_area)) else clean
    sample_lab = lab[sample_mask]

    # Subsample up to 2000 points for clustering and 360 for silhouette scoring
    if len(sample_lab) > 2000:
        idx = np.linspace(0, len(sample_lab) - 1, 2000, dtype=np.int64)
        fit_lab = sample_lab[idx]
    else:
        fit_lab = sample_lab

    # Check if essentially single-color
    med_lab = np.median(fit_lab, axis=0)
    spread_p95 = float(np.percentile(np.linalg.norm(fit_lab - med_lab, axis=1), 95))

    if spread_p95 < 11.0 or len(fit_lab) < 20:
        centroids = med_lab[None, :].astype(np.float32)
    else:
        if len(fit_lab) > 360:
            s_idx = np.linspace(0, len(fit_lab) - 1, 360, dtype=np.int64)
            sil_pts = fit_lab[s_idx]
        else:
            sil_pts = fit_lab

        best_k = 1
        best_sil = 0.38  # require meaningful separation to split a monochrome object
        best_centroids = med_lab[None, :].astype(np.float32)
        max_k = min(8, max(2, len(sil_pts) // 10))
        for k in range(2, max_k + 1):
            _, c_k = _kmeans_lab(fit_lab, k)
            # Reject k if any two centroids are closer than ΔE = 11 (over-splitting one shaded color)
            too_close = False
            for i in range(k):
                for j in range(i + 1, k):
                    if float(np.linalg.norm(c_k[i] - c_k[j])) < 11.0:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                continue
            d2_sil = ((sil_pts[:, None, :] - c_k[None, :, :]) ** 2).sum(axis=2)
            sil_labels = np.argmin(d2_sil, axis=1).astype(np.int32)
            sil = _silhouette_score(sil_pts, sil_labels, k)
            if sil > best_sil + 1e-4:
                best_sil = sil
                best_k = k
                best_centroids = c_k
        centroids = best_centroids

    # Assign all foreground pixels to their nearest Lab centroid
    fg_ys, fg_xs = np.nonzero(mask)
    fg_lab = lab[fg_ys, fg_xs]
    d2_all = ((fg_lab[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    fg_labels = np.argmin(d2_all, axis=1).astype(np.int32)

    label_img = np.full(mask.shape, -1, dtype=np.int32)
    label_img[fg_ys, fg_xs] = fg_labels

    # Re-assign thin stroke pixels inside foreground to the nearest clean pixel's label
    # so ink lines never slice a single part into fragments.
    if strokes.any() and len(centroids) > 1:
        clean_lbl = np.where(clean, label_img, -1)
        if _fid._ndi is not None:
            _, indices = _fid._ndi.distance_transform_edt(clean_lbl < 0, return_indices=True)
            filled = clean_lbl[indices[0], indices[1]]
            label_img = np.where(strokes, filled, label_img)
        else:
            # 2-pass dilation fallback
            cur = clean_lbl.copy()
            for _ in range(3):
                unk = (cur < 0) & mask
                if not unk.any():
                    break
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    sh = _fid._shift_arr(cur, dx, dy)
                    take = unk & (sh >= 0)
                    cur[take] = sh[take]
                    unk = (cur < 0) & mask
            label_img = np.where(strokes & (cur >= 0), cur, label_img)

    regions: list[dict[str, Any]] = []
    for ci in range(len(centroids)):
        cmask = label_img == ci
        if int(cmask.sum()) < min_px:
            continue
        # Light morphological close on interior noise, clamped strictly inside foreground mask
        cmask_clean = _fid._erode(_fid._dilate(cmask, 1), 1) & mask
        if int(cmask_clean.sum()) < min_px:
            cmask_clean = cmask
        comps = _fid._components(cmask_clean, min_px)
        for comp in comps:
            comp_clean = comp & clean
            color_src = comp_clean if int(comp_clean.sum()) >= max(4, int(comp.sum()) // 4) else comp
            med_rgb = np.median(rgb[color_src], axis=0)
            med_lab_c = np.median(lab[color_src], axis=0)
            r_i, g_i, b_i = (int(np.clip(round(float(v)), 0, 255)) for v in med_rgb)
            hex_col = f"#{r_i:02x}{g_i:02x}{b_i:02x}"

            ys, xs = np.nonzero(comp)
            # Pixel extent corners [xs.min(), xs.max()+1], [ys.min(), ys.max()+1]
            px_corners = np.array([xs.min(), xs.max() + 1, xs.min(), xs.max() + 1], dtype=np.float64)
            py_corners = np.array([ys.min(), ys.min(), ys.max() + 1, ys.max() + 1], dtype=np.float64)
            wa, wb = frame.px_to_world_2d(view, px_corners, py_corners)
            a0, a1 = float(wa.min()), float(wa.max())
            b0, b1 = float(wb.min()), float(wb.max())

            outline = _extract_outline_world(comp, frame, view, dp_eps)
            regions.append({
                "view": view,
                "mask": comp,
                "areaPx": int(comp.sum()),
                "color": hex_col,
                "rgb": np.array([r_i, g_i, b_i], dtype=np.float32),
                "lab": med_lab_c.astype(np.float32),
                "aRange": (a0, a1),
                "bRange": (b0, b1),
                "bbox2d": [round(a0, 4), round(b0, 4), round(a1, 4), round(b1, 4)],
                "outline": outline,
            })

    regions.sort(key=lambda r: r["areaPx"], reverse=True)
    return regions


# ---------------------------------------------------------------------------
# Cross-view matching & symmetry
# ---------------------------------------------------------------------------

def _interval_iou(r1: tuple[float, float], r2: tuple[float, float]) -> float:
    lo = max(r1[0], r2[0])
    hi = min(r1[1], r2[1])
    inter = max(0.0, hi - lo)
    union = max(r1[1], r2[1]) - min(r1[0], r2[0])
    return float(inter / union) if union > 1e-9 else 0.0


def _interval_containment(r1: tuple[float, float], r2: tuple[float, float]) -> float:
    """Fraction of the shorter interval covered by the longer interval (handles partial occlusion in one view)."""
    lo = max(r1[0], r2[0])
    hi = min(r1[1], r2[1])
    inter = max(0.0, hi - lo)
    shorter = min(r1[1] - r1[0], r2[1] - r2[0])
    return float(inter / shorter) if shorter > 1e-9 else 0.0


def _delta_e(r1: dict[str, Any], r2: dict[str, Any]) -> float:
    return float(np.linalg.norm(r1["lab"] - r2["lab"]))


def _merge_interval(r1: tuple[float, float] | None, r2: tuple[float, float] | None) -> list[float]:
    if r1 is not None and r2 is not None:
        # If one view is partially occluded (shorter interval mostly contained inside the longer one),
        # keep the unoccluded outer extent rather than shrinking the 3D bbox toward the clipped silhouette.
        if _interval_iou(r1, r2) < 0.5 and _interval_containment(r1, r2) >= 0.8:
            longer = r1 if (r1[1] - r1[0]) >= (r2[1] - r2[0]) else r2
            return [round(longer[0], 4), round(longer[1], 4)]
        return [round(0.5 * (r1[0] + r2[0]), 4), round(0.5 * (r1[1] + r2[1]), 4)]
    r = r1 if r1 is not None else r2
    assert r is not None
    return [round(r[0], 4), round(r[1], 4)]


def _blend_hex(regs: list[dict[str, Any]]) -> str:
    weights = np.array([max(1, r["areaPx"]) for r in regs], dtype=np.float64)
    rgb = sum(r["rgb"] * w for r, w in zip(regs, weights)) / float(weights.sum())
    r_i, g_i, b_i = (int(np.clip(round(float(v)), 0, 255)) for v in rgb)
    return f"#{r_i:02x}{g_i:02x}{b_i:02x}"


def _match_parts(
    by_view: dict[str, list[dict[str, Any]]],
    frame: _ReferenceFrame,
    max_parts: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Match segmented regions across top/side/front by shared-axis IoU >= 0.5 and ΔE < 15. Last, how many parts
    beyond `max_parts` were left out, the smallest ones."""
    T = by_view["top"]    # aRange = X, bRange = Y
    S = by_view["side"]   # aRange = Y, bRange = Z
    F = by_view["front"]  # aRange = X, bRange = Z

    iou_thresh = 0.5
    de_thresh = 15.0

    # Pairwise compatibility tables (strict IoU >= 0.5 and ΔE < 15)
    ts_ok: dict[tuple[int, int], tuple[float, float]] = {}
    for ti, t in enumerate(T):
        for si, s in enumerate(S):
            de = _delta_e(t, s)
            if de < de_thresh:
                iou = _interval_iou(t["bRange"], s["aRange"])  # shared Y
                if iou >= iou_thresh:
                    ts_ok[(ti, si)] = (iou, de)

    sf_ok: dict[tuple[int, int], tuple[float, float]] = {}
    for si, s in enumerate(S):
        for fi, f in enumerate(F):
            de = _delta_e(s, f)
            if de < de_thresh:
                iou = _interval_iou(s["bRange"], f["bRange"])  # shared Z
                if iou >= iou_thresh:
                    sf_ok[(si, fi)] = (iou, de)

    tf_ok: dict[tuple[int, int], tuple[float, float]] = {}
    for ti, t in enumerate(T):
        for fi, f in enumerate(F):
            de = _delta_e(t, f)
            if de < de_thresh:
                iou = _interval_iou(t["aRange"], f["aRange"])  # shared X
                if iou >= iou_thresh:
                    tf_ok[(ti, fi)] = (iou, de)

    # 1. Collect 3-view triplets (ti, si, fi):
    #    - Strict: all 3 pairs pass IoU >= 0.5 and ΔE < 15.
    #    - Partially occluded in 1 view: 2 pairs pass strict IoU >= 0.5 and the 3rd pair has ΔE < 15
    #      with interval containment >= 0.8 (e.g., a cylinder partly behind a box in front view).
    triplets: list[tuple[int, float, float, int, int, int]] = []
    for ti, t in enumerate(T):
        for si, s in enumerate(S):
            for fi, f in enumerate(F):
                e_ts = ts_ok.get((ti, si))
                e_sf = sf_ok.get((si, fi))
                e_tf = tf_ok.get((ti, fi))
                strict_cnt = int(e_ts is not None) + int(e_sf is not None) + int(e_tf is not None)
                if strict_cnt < 2:
                    continue
                if strict_cnt == 3:
                    assert e_ts is not None and e_sf is not None and e_tf is not None
                    mean_iou = (e_ts[0] + e_sf[0] + e_tf[0]) / 3.0
                    max_de = max(e_ts[1], e_sf[1], e_tf[1])
                    score = mean_iou * (1.0 - max_de / 60.0)
                    triplets.append((1, score, mean_iou, ti, si, fi))
                else:
                    # Verify the 3rd pair is same color and contained (partial occlusion)
                    if e_ts is None:
                        de3 = _delta_e(t, s)
                        cont3 = _interval_containment(t["bRange"], s["aRange"])
                        other_ious = (e_sf[0], e_tf[0])  # type: ignore[index]
                        other_des = (e_sf[1], e_tf[1])   # type: ignore[index]
                    elif e_sf is None:
                        de3 = _delta_e(s, f)
                        cont3 = _interval_containment(s["bRange"], f["bRange"])
                        other_ious = (e_ts[0], e_tf[0])  # type: ignore[index]
                        other_des = (e_ts[1], e_tf[1])   # type: ignore[index]
                    else:
                        de3 = _delta_e(t, f)
                        cont3 = _interval_containment(t["aRange"], f["aRange"])
                        other_ious = (e_ts[0], e_sf[0])  # type: ignore[index]
                        other_des = (e_ts[1], e_sf[1])   # type: ignore[index]
                    if de3 < de_thresh and cont3 >= 0.8:
                        mean_iou = (other_ious[0] + other_ious[1] + 0.5 * cont3) / 3.0
                        max_de = max(other_des[0], other_des[1], de3)
                        score = mean_iou * (1.0 - max_de / 60.0)
                        triplets.append((0, score, mean_iou, ti, si, fi))

    # Strict 3-view triplets first, then partially occluded 3-view triplets
    triplets.sort(key=lambda x: (x[0], x[1]), reverse=True)
    used_t: set[int] = set()
    used_s: set[int] = set()
    used_f: set[int] = set()
    used_pairs: set[tuple[str, int, str, int]] = set()
    matched_records: list[dict[str, Any]] = []

    for is_strict, score, mean_iou, ti, si, fi in triplets:
        # Allow a component to be shared across multiple parts (e.g. two X-symmetric blocks share
        # one side silhouette) as long as at least 2 of the 3 views are unused AND no pair repeats.
        fresh_cnt = int(ti not in used_t) + int(si not in used_s) + int(fi not in used_f)
        pairs = (
            ("t", ti, "s", si),
            ("s", si, "f", fi),
            ("t", ti, "f", fi),
        )
        if fresh_cnt < 2 or any(p in used_pairs for p in pairs):
            continue
        used_t.add(ti)
        used_s.add(si)
        used_f.add(fi)
        used_pairs.update(pairs)
        t_reg, s_reg, f_reg = T[ti], S[si], F[fi]
        base_conf = 0.65 if is_strict else 0.55
        conf = round(float(np.clip(base_conf + 0.35 * mean_iou, 0.0, 1.0)), 3)
        matched_records.append({
            "regs": {"top": t_reg, "side": s_reg, "front": f_reg},
            "visibleIn": ["top", "side", "front"],
            "confidence": conf,
        })

    # 2. Match remaining strictly-unused components into 2-view pairs
    pair_cands: list[tuple[float, float, str, int, str, int]] = []
    for (ti, si), (iou, de) in ts_ok.items():
        if ti not in used_t and si not in used_s:
            pair_cands.append((iou * (1.0 - de / 60.0), iou, "top", ti, "side", si))
    for (si, fi), (iou, de) in sf_ok.items():
        if si not in used_s and fi not in used_f:
            pair_cands.append((iou * (1.0 - de / 60.0), iou, "side", si, "front", fi))
    for (ti, fi), (iou, de) in tf_ok.items():
        if ti not in used_t and fi not in used_f:
            pair_cands.append((iou * (1.0 - de / 60.0), iou, "top", ti, "front", fi))

    pair_cands.sort(key=lambda x: x[0], reverse=True)
    used_map = {"top": used_t, "side": used_s, "front": used_f}
    for score, iou, v1, i1, v2, i2 in pair_cands:
        if i1 in used_map[v1] or i2 in used_map[v2]:
            continue
        used_map[v1].add(i1)
        used_map[v2].add(i2)
        regs = {v1: by_view[v1][i1], v2: by_view[v2][i2]}
        vis = [v for v in ORTHO_VIEWS if v in regs]
        conf = round(float(np.clip(0.35 + 0.40 * iou, 0.0, 0.85)), 3)
        matched_records.append({
            "regs": regs,
            "visibleIn": vis,
            "confidence": conf,
        })

    # 3. Compute symmetry across X=0 for every matched part.
    # A part is symmetricX if in both top and front (where visible), mirroring its mask across X=0
    # has IoU >= 0.9 either with itself (centered symmetric part) OR with a same-color mirror twin
    # part sharing the same Y/Z interval (e.g. a left/right symmetric pair of blocks).
    def _is_symmetric_x(idx: int) -> bool:
        rec = matched_records[idx]
        regs = rec["regs"]
        if "top" not in regs and "front" not in regs:
            return False
        # First check self-symmetry across X=0
        self_ok = True
        for v in ("top", "front"):
            if v in regs:
                m = regs[v]["mask"]
                mm = frame.mirror_mask_x(v, m)
                if _fid._iou(m, mm) < 0.9:
                    self_ok = False
                    break
        if self_ok:
            return True
        # Otherwise check bilateral mirror twin among other matched parts
        for j, other in enumerate(matched_records):
            if j == idx:
                continue
            oregs = other["regs"]
            # Must match in both top and front if present
            checked = 0
            twin_ok = True
            for v in ("top", "front"):
                if v in regs:
                    if v not in oregs or _delta_e(regs[v], oregs[v]) >= de_thresh:
                        twin_ok = False
                        break
                    mm = frame.mirror_mask_x(v, regs[v]["mask"])
                    if _fid._iou(mm, oregs[v]["mask"]) < 0.9:
                        twin_ok = False
                        break
                    checked += 1
            if twin_ok and checked > 0:
                return True
        return False

    parts_out: list[dict[str, Any]] = []
    for idx, rec in enumerate(matched_records):
        regs = rec["regs"]
        t_reg = regs.get("top")
        s_reg = regs.get("side")
        f_reg = regs.get("front")
        xr = _merge_interval(t_reg["aRange"] if t_reg else None, f_reg["aRange"] if f_reg else None)
        yr = _merge_interval(t_reg["bRange"] if t_reg else None, s_reg["aRange"] if s_reg else None)
        zr = _merge_interval(s_reg["bRange"] if s_reg else None, f_reg["bRange"] if f_reg else None)
        vol = max(0.0, xr[1] - xr[0]) * max(0.0, yr[1] - yr[0]) * max(0.0, zr[1] - zr[0])
        parts_out.append({
            "_vol": vol,
            "color": _blend_hex(list(regs.values())),
            "bbox": {"x": xr, "y": yr, "z": zr},
            "outlines": {v: regs[v]["outline"] for v in ORTHO_VIEWS if v in regs},
            "visibleIn": rec["visibleIn"],
            "symmetricX": _is_symmetric_x(idx),
            "confidence": rec["confidence"],
        })

    parts_out.sort(key=lambda p: (len(p["visibleIn"]), p["_vol"]), reverse=True)
    left_out = len(parts_out) - max_parts
    parts_out = parts_out[:max_parts]
    for i, part in enumerate(parts_out, start=1):
        part.pop("_vol", None)
        part["id"] = f"p{i:02d}"

    # Reorder keys cleanly
    ordered_parts = [
        {
            "id": p["id"],
            "color": p["color"],
            "bbox": p["bbox"],
            "outlines": p["outlines"],
            "visibleIn": p["visibleIn"],
            "symmetricX": p["symmetricX"],
            "confidence": p["confidence"],
        }
        for p in parts_out
    ]

    # 4. Collect unmatched regions
    unmatched: list[dict[str, Any]] = []
    for v in ORTHO_VIEWS:
        for idx, reg in enumerate(by_view[v]):
            if idx not in used_map[v]:
                unmatched.append({
                    "view": v,
                    "bbox2d": reg["bbox2d"],
                    "color": reg["color"],
                })

    return ordered_parts, unmatched, max(0, left_out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_reference_parts(
    ref_image_path: str | Path,
    *,
    quadrants: dict[str, list[int]] | None = None,
    target_length: float | None = None,
    max_parts: int = 24,
) -> dict[str, Any]:
    """Measure a 4-view sheet into unified-scale 3D parts, colors, symmetry, and simplified outlines."""
    if target_length is not None and (not math.isfinite(float(target_length)) or float(target_length) <= 0.0):
        raise ValueError("target_length must be a positive finite number")
    views = _fid.load_reference_views(ref_image_path, quadrants=quadrants)
    return measure_view_parts(views, target_length=target_length, max_parts=max_parts)


def measure_view_parts(views: dict[str, tuple[np.ndarray, np.ndarray]], *,
                       target_length: float | None = None, max_parts: int = 24) -> dict[str, Any]:
    """Measure pre-split views in the same top (Y, X), side (Y, Z), front (X, Z) convention."""
    ortho_masks = {k: views[k][1] for k in ORTHO_VIEWS if k in views}
    align = _fid.hull_alignment(ortho_masks)
    if align is None:
        raise ValueError("Reference sheet is missing one or more non-empty orthographic views (top/side/front)")

    frame = _ReferenceFrame(ortho_masks, align, target_length)
    dp_eps = 0.005 * frame.longest

    overall_outlines = {
        k: _extract_outline_world(ortho_masks[k], frame, k, dp_eps)
        for k in ORTHO_VIEWS
    }

    by_view: dict[str, list[dict[str, Any]]] = {}
    for k in ORTHO_VIEWS:
        rgb, mask = views[k]
        by_view[k] = _segment_view_regions(rgb, mask, frame, k, dp_eps)

    parts, unmatched, left_out = _match_parts(by_view, frame, max_parts=max(1, int(max_parts)))
    pairs = paired_candidates(views, frame, max_parts=int(max_parts), outline=_outline01)

    return {
        "units": frame.units,
        "scale": {
            "longest": round(frame.longest, 4),
            "dimensions": [round(frame.W, 4), round(frame.L, 4), round(frame.H, 4)],
        },
        "axes": dict(AXES_SPEC),
        "outlineCoords": dict(OUTLINE_COORDS),
        "overall": {"outlines": overall_outlines},
        "parts": parts,
        "pairedCandidates": pairs,
        "topFlip": [frame.flip_l, frame.flip_w],
        "pairing": {
            "basis": "Mirrored top regions, matching side projection and front silhouette support.",
            "coordinates": "bbox01 and pivot01 use each view's foreground extent, increasing X, Y, Z. "
                           "outline01 is top [X,Y] paint. sideOutline01 is side [Y,Z] paint.",
            "uncertainty": "Colour patches can be paint on a shared surface. Shapes and pivots are estimates. "
                           "Validate against the final mesh before treating a pair as movable parts.",
        },
        "unmatched": unmatched,
        **({"smallerPartsLeftOut": left_out} if left_out else {}),  # raise max_parts to see them
    }


def _parse_view_bbox(view: str, bbox: Any) -> tuple[float, float, float, float]:
    """Parse bbox in view's world coordinates: accepts dict (e.g. {'x': [a,b], 'y': [c,d]}) or [a0, b0, a1, b1]."""
    ax_a, ax_b = OUTLINE_COORDS[view]
    if isinstance(bbox, dict):
        ra = bbox.get(ax_a)
        rb = bbox.get(ax_b)
        if not (isinstance(ra, (list, tuple)) and len(ra) == 2 and isinstance(rb, (list, tuple)) and len(rb) == 2):
            raise ValueError(f"bbox dict for view '{view}' must contain '{ax_a}': [min, max] and '{ax_b}': [min, max]")
        a0, a1 = float(ra[0]), float(ra[1])
        b0, b1 = float(rb[0]), float(rb[1])
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        a0, b0, a1, b1 = (float(v) for v in bbox)
    else:
        raise ValueError(f"bbox must be [a0, b0, a1, b1] or {{'{ax_a}': [min, max], '{ax_b}': [min, max]}}")
    if a0 > a1:
        a0, a1 = a1, a0
    if b0 > b1:
        b0, b1 = b1, b0
    return a0, b0, a1, b1


def extract_reference_outline(
    ref_image_path: str | Path,
    view: str,
    bbox: Any,
    *,
    quadrants: dict[str, list[int]] | None = None,
    target_length: float | None = None,
) -> dict[str, Any]:
    """Extract the simplified foreground outline inside a caller-specified world-unit rectangle of one view."""
    v = str(view or "").strip().lower()
    if v not in ORTHO_VIEWS:
        raise ValueError(f"view must be one of {ORTHO_VIEWS}, got {view!r}")
    if target_length is not None and (not math.isfinite(float(target_length)) or float(target_length) <= 0.0):
        raise ValueError("target_length must be a positive finite number")

    a0, b0, a1, b1 = _parse_view_bbox(v, bbox)
    views = _fid.load_reference_views(ref_image_path, quadrants=quadrants)
    ortho_masks = {k: views[k][1] for k in ORTHO_VIEWS if k in views}
    align = _fid.hull_alignment(ortho_masks)
    if align is None:
        raise ValueError("Reference sheet is missing one or more non-empty orthographic views (top/side/front)")

    frame = _ReferenceFrame(ortho_masks, align, target_length)
    dp_eps = 0.005 * frame.longest
    mask = ortho_masks[v]
    h, w = mask.shape

    # Convert the 4 world-space box corners to pixel bounds
    corners_px = [
        frame.world_2d_to_px(v, a, b)
        for a in (a0, a1)
        for b in (b0, b1)
    ]
    px_min = max(0, int(math.floor(min(c[0] for c in corners_px))))
    px_max = min(w, int(math.ceil(max(c[0] for c in corners_px))))
    py_min = max(0, int(math.floor(min(c[1] for c in corners_px))))
    py_max = min(h, int(math.ceil(max(c[1] for c in corners_px))))

    sub = np.zeros_like(mask, dtype=bool)
    if px_max > px_min and py_max > py_min:
        sub[py_min:py_max, px_min:px_max] = mask[py_min:py_max, px_min:px_max]

    outline = _extract_outline_world(sub, frame, v, dp_eps) if sub.any() else []
    ax_a, ax_b = OUTLINE_COORDS[v]
    return {
        "units": frame.units,
        "view": v,
        "coords": [ax_a, ax_b],
        "bbox": {ax_a: [round(a0, 4), round(a1, 4)], ax_b: [round(b0, 4), round(b1, 4)]},
        "pixelCount": int(sub.sum()),
        "outline": outline,
    }
