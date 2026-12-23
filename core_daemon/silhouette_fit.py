"""Orthographic silhouette fitting of a mesh to a 4-view reference (pure NumPy, runs on CPU anywhere).

Takes a mesh (world-space vertices + triangles, product axes: length +Y, width +X, height +Z) and the top / side /
front silhouettes of a 4-view reference, and moves vertices so the mesh's bbox-normalised orthographic silhouettes
match the reference — the same registration `core_daemon.fidelity` scores with.

Energy per view (pixel units on a `canvas` x `canvas` frame):
  outside    vertices projected outside the reference silhouette are pulled in along the distance field
  coverage   reference boundary pixels not yet covered by the mesh pull the nearest outer-contour vertex out
plus a Laplacian smoothness term on the displacement. The summed gradient is smoothed over the mesh graph
(a few Jacobi steps of (I + lambda L)^-1, the "large steps" preconditioner) so sparse contour forces move whole
surface regions coherently instead of dragging single vertices into spikes. Reference holes are filled before
fitting: deformation cannot change topology, and holes are reported by the structure score instead.

Deformation model (`mode`):
  lattice (default)  displacements live on a coarse 3D control grid (free-form deformation, trilinear weights):
                     every part of a multi-part model moves with the same spatially smooth field, so separate
                     panels / frames / bolts stay aligned and keep their shape. Rigid vertices (small parts,
                     `fixed_mask`) ride the field as a whole: each connected rigid piece only translates.
  vertex             free per-vertex displacement smoothed over the mesh graph. Fits organic single shells more
                     closely, but disconnected parts are not coupled and can drift apart; use on one-piece meshes.

The current silhouette is re-rasterised every `renorm_every` iterations by splatting surface samples; the bbox
normalisation is refreshed at the same time. The best iterate (mean IoU) is returned.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .fidelity import ORTHO_VIEWS, PAD, _boundary, _dilate, _erode, _fit_canvas, _iou, _nn_dist, _points

try:
    from scipy import ndimage as _ndi  # type: ignore
except Exception:  # pragma: no cover
    _ndi = None


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def _edges(faces: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e = np.sort(e, axis=1)
    key = e[:, 0].astype(np.int64) * n + e[:, 1]
    _, idx = np.unique(key, return_index=True)
    e = e[idx]
    return e[:, 0], e[:, 1]


def _neighbor_sum(x: np.ndarray, ei: np.ndarray, ej: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n,) + x.shape[1:], dtype=np.float64)
    for d in range(x.shape[1]):
        out[:, d] = np.bincount(ei, weights=x[ej, d], minlength=n) + np.bincount(ej, weights=x[ei, d], minlength=n)
    return out


def _laplacian(x: np.ndarray, ei: np.ndarray, ej: np.ndarray, deg: np.ndarray) -> np.ndarray:
    n = len(x)
    return x - _neighbor_sum(x, ei, ej, n) / np.maximum(deg, 1)[:, None]


def _precondition(g: np.ndarray, ei: np.ndarray, ej: np.ndarray, deg: np.ndarray, lam: float, iters: int) -> np.ndarray:
    """Approximate (I + lam * (D - A))^-1 g with Jacobi sweeps."""
    if lam <= 0 or iters <= 0:
        return g
    u = g.copy()
    denom = (1.0 + lam * deg)[:, None]
    for _ in range(iters):
        u = (g + lam * _neighbor_sum(u, ei, ej, len(g))) / denom
    return u


class _Lattice:
    """Trilinear free-form-deformation grid over the mesh bbox; displacement(v) = sum_k w_k(v) * D[idx_k(v)]."""

    def __init__(self, v: np.ndarray, cell_ratio: float = 1.0 / 6.0, max_cells: int = 12) -> None:
        lo, hi = v.min(0), v.max(0)
        ext = np.maximum(hi - lo, 1e-9)
        diag = float(np.linalg.norm(ext))
        pad = 0.04 * ext + 1e-6
        lo, hi = lo - pad, hi + pad
        cells = np.clip(np.round((hi - lo) / max(1e-9, cell_ratio * diag)).astype(np.int64), 1, max_cells)
        self.shape = tuple(int(c) + 1 for c in cells)
        t = (v - lo) / (hi - lo) * cells
        i0 = np.clip(np.floor(t).astype(np.int64), 0, cells - 1)
        fr = np.clip(t - i0, 0.0, 1.0)
        ny, nz = self.shape[1], self.shape[2]
        idx, w = [], []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx.append(((i0[:, 0] + dx) * ny + (i0[:, 1] + dy)) * nz + (i0[:, 2] + dz))
                    w.append((fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2]))
        self.idx = np.stack(idx, 1)
        self.w = np.stack(w, 1)
        self.n = int(np.prod(self.shape))
        # 6-neighbour grid edges, for smoothing on the control grid
        g = np.arange(self.n).reshape(self.shape)
        e = [np.stack([g[:-1].ravel(), g[1:].ravel()], 1), np.stack([g[:, :-1].ravel(), g[:, 1:].ravel()], 1),
             np.stack([g[:, :, :-1].ravel(), g[:, :, 1:].ravel()], 1)]
        e = np.concatenate([x for x in e if len(x)], 0) if any(len(x) for x in e) else np.zeros((0, 2), dtype=np.int64)
        self.ei, self.ej = e[:, 0], e[:, 1]
        self.deg = (np.bincount(self.ei, minlength=self.n) + np.bincount(self.ej, minlength=self.n)).astype(np.float64)

    def displace(self, d_ctrl: np.ndarray) -> np.ndarray:
        return (self.w[:, :, None] * d_ctrl[self.idx]).sum(1)

    def pull_back(self, g_vert: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n, 3), dtype=np.float64)
        flat_i = self.idx.ravel()
        for d in range(3):
            out[:, d] = np.bincount(flat_i, weights=(self.w * g_vert[:, d : d + 1]).ravel(), minlength=self.n)
        return out


def _components(n: int, ei: np.ndarray, ej: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Connected-component labels (over edges with both ends in `members`); -1 for non-members."""
    lab = np.full(n, -1, dtype=np.int64)
    if not members.any():
        return lab
    keep = members[ei] & members[ej]
    a, b = ei[keep], ej[keep]
    try:
        from scipy.sparse import coo_matrix  # type: ignore
        from scipy.sparse.csgraph import connected_components  # type: ignore

        _, comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
        lab[members] = comp[members]
        return lab
    except Exception:
        cur = np.arange(n, dtype=np.int64)
        for _ in range(4096):  # label propagation
            m = np.minimum(cur[a], cur[b])
            nxt = cur.copy()
            np.minimum.at(nxt, a, m)
            np.minimum.at(nxt, b, m)
            nxt = nxt[nxt]
            if np.array_equal(nxt, cur):
                break
            cur = nxt
        lab[members] = cur[members]
        return lab


def _rigid_ride(disp: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Replace each rigid piece's displacement by its mean (pure translation)."""
    rig = labels >= 0
    if not rig.any():
        return disp
    _, inv = np.unique(labels[rig], return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    out = disp.copy()
    sub = np.empty((int(rig.sum()), 3))
    for d in range(3):
        sub[:, d] = (np.bincount(inv, weights=disp[rig, d]) / cnt)[inv]
    out[rig] = sub
    return out


# ---------------------------------------------------------------------------
# Projection & rasterisation
# ---------------------------------------------------------------------------

def _project(v: np.ndarray, view: str, front_el: float, cy: float) -> np.ndarray:
    """World -> (a, b) image-plane coordinates (b grows downwards)."""
    if view == "top":
        return np.stack([v[:, 1], v[:, 0]], axis=1)
    if view == "side":
        return np.stack([v[:, 1], -v[:, 2]], axis=1)
    z = v[:, 2] * math.cos(front_el) + (v[:, 1] - cy) * math.sin(front_el)
    return np.stack([v[:, 0], -z], axis=1)


def _back_grad(g_ab: np.ndarray, view: str, front_el: float) -> np.ndarray:
    """d(energy)/d(world) from d(energy)/d(a, b)."""
    g = np.zeros((len(g_ab), 3), dtype=np.float64)
    if view == "top":
        g[:, 1] += g_ab[:, 0]
        g[:, 0] += g_ab[:, 1]
    elif view == "side":
        g[:, 1] += g_ab[:, 0]
        g[:, 2] -= g_ab[:, 1]
    else:
        g[:, 0] += g_ab[:, 0]
        g[:, 2] -= g_ab[:, 1] * math.cos(front_el)
        g[:, 1] -= g_ab[:, 1] * math.sin(front_el)
    return g


class _Frame:
    """Bbox normalisation of one view onto the canvas, matching fidelity._fit_canvas."""

    def __init__(self, ab: np.ndarray, canvas: int):
        lo, hi = ab.min(0), ab.max(0)
        span = np.maximum(hi - lo, 1e-9)
        self.s = (canvas - 2 * PAD) / float(span.max())
        self.c = 0.5 * (lo + hi)
        self.half = canvas / 2.0

    def to_px(self, ab: np.ndarray) -> np.ndarray:
        return (ab - self.c) * self.s + self.half


def _rasterize(px: np.ndarray, faces: np.ndarray, canvas: int, rng: np.random.Generator, fill: bool = True) -> np.ndarray:
    """Silhouette by splatting area-proportional barycentric samples of every projected triangle.

    About 4 samples per covered pixel (no per-triangle cap: large flat faces must not come out porous), then a
    1 px closing. With `fill`, enclosed background is filled like the reference (deformation cannot open or close
    see-through gaps, so they must not count as silhouette error)."""
    t = px[faces]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    edge = np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1))
    cnt = np.clip(np.ceil(area * 4.0 + edge * 1.5).astype(np.int64), 1, 4 * canvas * canvas)
    m = np.zeros((canvas, canvas), dtype=bool)
    total = int(cnt.sum())
    step = 4_000_000
    fi_all = np.repeat(np.arange(len(faces)), cnt)
    for s0 in range(0, total, step):
        fi = fi_all[s0 : s0 + step]
        r1, r2 = rng.random(len(fi)), rng.random(len(fi))
        for c0 in range(0, len(fi), 32768):  # blocks that stay in the processor cache
            part = slice(c0, c0 + 32768)
            sq, second = np.sqrt(r1[part]), r2[part]
            corners = t[fi[part]]
            wa, wb, wc = 1 - sq, sq * (1 - second), sq * second
            xi, yi = (np.floor(wa * corners[:, 0, ax] + wb * corners[:, 1, ax] + wc * corners[:, 2, ax]).astype(np.int64)
                      for ax in (0, 1))
            ok = (xi >= 0) & (xi < canvas) & (yi >= 0) & (yi < canvas)
            m[yi[ok], xi[ok]] = True
    # vertices themselves (thin features) + 1 px closing for splat gaps
    vx, vy = np.floor(px[:, 0]).astype(np.int64), np.floor(px[:, 1]).astype(np.int64)
    ok = (vx >= 0) & (vx < canvas) & (vy >= 0) & (vy < canvas)
    m[vy[ok], vx[ok]] = True
    m = _erode(_dilate(m, 1), 1)
    return _fill_holes(m) if fill else m


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    if _ndi is not None:
        return _ndi.binary_fill_holes(mask)
    from .blueprint_vision import _exterior_flood_fill

    return mask | ~_exterior_flood_fill(~mask)


def _outside_field(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance (px) to the mask for outside pixels (0 inside) and its gradient."""
    if _ndi is not None:
        d = _ndi.distance_transform_edt(~mask).astype(np.float32)
    else:
        h, w = mask.shape
        bpts = _points(_boundary(mask), 2500)
        ys, xs = np.nonzero(~mask)
        d = np.zeros((h, w), dtype=np.float32)
        if len(xs):
            d[ys, xs] = _nn_dist(np.stack([xs, ys], 1).astype(np.float32), bpts)
    gy, gx = np.gradient(d)
    return d, gx.astype(np.float32), gy.astype(np.float32)


def _bilinear(field: np.ndarray, px: np.ndarray) -> np.ndarray:
    h, w = field.shape
    x = np.clip(px[:, 0] - 0.5, 0, w - 1.001)
    y = np.clip(px[:, 1] - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    return (field[y0, x0] * (1 - fx) * (1 - fy) + field[y0, x0 + 1] * fx * (1 - fy)
            + field[y0 + 1, x0] * (1 - fx) * fy + field[y0 + 1, x0 + 1] * fx * fy)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _prepare_refs(ref_masks: dict[str, np.ndarray], canvas: int) -> dict[str, dict[str, Any]]:
    refs = {}
    for k in ORTHO_VIEWS:
        if k not in ref_masks or not np.asarray(ref_masks[k]).any():
            continue
        _, rm, _ = _fit_canvas(None, np.asarray(ref_masks[k], dtype=bool), canvas)
        rf = _fill_holes(rm)
        d, gx, gy = _outside_field(rf)
        refs[k] = {"mask": rf, "d": d, "gx": gx, "gy": gy, "bnd": _points(_boundary(rf), 3000)}
    return refs


def _view_ious(v: np.ndarray, faces: np.ndarray, refs: dict[str, dict[str, Any]], canvas: int, front_el: float, rng: np.random.Generator) -> dict[str, float]:
    cy = 0.5 * (v[:, 1].min() + v[:, 1].max())
    out = {}
    for k, r in refs.items():
        ab = _project(v, k, front_el, cy)
        px = _Frame(ab, canvas).to_px(ab)
        out[k] = _iou(r["mask"], _rasterize(px, faces, canvas, rng))
    return out


def reference_proportions(ref_masks: dict[str, np.ndarray]) -> dict[str, float] | None:
    """Width/length and height/length of the object implied by the three silhouettes (log least squares)."""
    ext = {}
    for k in ORTHO_VIEWS:
        m = np.asarray(ref_masks.get(k)) if k in ref_masks else None
        if m is None or not m.any():
            return None
        ys, xs = np.nonzero(m)
        ext[k] = (float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))
    rows = [[1, 0, 0, 1, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 1]]
    rhs = [math.log(ext["top"][0]), math.log(ext["top"][1]), math.log(ext["side"][0]), math.log(ext["side"][1]),
           math.log(ext["front"][0]), math.log(ext["front"][1])]
    sol, *_ = np.linalg.lstsq(np.array(rows, dtype=np.float64), np.array(rhs), rcond=None)
    return {"width_over_length": math.exp(sol[1] - sol[0]), "height_over_length": math.exp(sol[2] - sol[0])}


def match_proportions(verts: np.ndarray, ref_masks: dict[str, np.ndarray], clamp: tuple[float, float] = (0.3, 3.0)) -> tuple[np.ndarray, dict[str, Any]]:
    """Anisotropic X / Z scale (Y = length kept) so the mesh bbox has the reference's L:W:H."""
    prop = reference_proportions(ref_masks)
    if prop is None:
        return verts, {"applied": False}
    lo, hi = verts.min(0), verts.max(0)
    size = np.maximum(hi - lo, 1e-9)
    sx = float(np.clip(prop["width_over_length"] / (size[0] / size[1]), *clamp))
    sz = float(np.clip(prop["height_over_length"] / (size[2] / size[1]), *clamp))
    c = 0.5 * (lo + hi)
    c[2] = lo[2]  # keep the model on its ground plane
    out = (verts - c) * np.array([sx, 1.0, sz]) + c
    return out, {"applied": True, "scaleX": round(sx, 4), "scaleZ": round(sz, 4), "reference": {k: round(v, 4) for k, v in prop.items()}}


def fit_silhouettes(
    verts: np.ndarray,
    faces: np.ndarray,
    ref_masks: dict[str, np.ndarray],
    *,
    iters: int = 240,
    canvas: int = 384,
    lr: float = 0.004,
    smooth_weight: float = 2.0,
    precond_lambda: float = 4.0,
    precond_iters: int = 12,
    renorm_every: int = 8,
    max_disp_ratio: float = 0.08,
    fixed_mask: np.ndarray | None = None,
    front_elevation_deg: float = 0.0,
    auto_orient: bool = True,
    proportions: bool = True,
    time_budget_s: float = 120.0,
    seed: int = 3,
    mode: str = "lattice",
    lattice_cell_ratio: float = 1.0 / 6.0,
    lattice_smooth: float = 0.05,
    dead_zone_px: float | None = None,
    min_gain_iou: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit mesh silhouettes to reference top/side/front masks. Returns (new_verts, report).

    mode="lattice" (default) deforms through a smooth 3D control grid (safe for multi-part hard-surface models);
    mode="vertex" moves vertices freely (closer fit on one-piece meshes). `fixed_mask` vertices: in vertex mode they
    stay put; in lattice mode each connected fixed piece moves rigidly (translation) with the field.
    """
    if mode not in ("lattice", "vertex"):
        raise ValueError("mode must be 'lattice' or 'vertex'")
    # silhouette disagreements below ~0.4% of the view extent are rasterisation / anti-aliasing noise: never chase them
    dz = float(dead_zone_px) if dead_zone_px is not None else 1.0 * canvas / 256.0
    t0 = time.time()
    rng = np.random.default_rng(seed)
    v0 = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
        raise ValueError("faces must be an (M, 3) triangle index array")
    n = len(v0)
    refs = _prepare_refs(ref_masks, canvas)
    if not refs:
        raise ValueError("ref_masks needs at least one non-empty top / side / front silhouette")
    front_el = math.radians(float(front_elevation_deg))
    report: dict[str, Any] = {"views": list(refs), "vertices": n, "triangles": int(len(f)), "canvas": canvas, "mode": mode, "deadZonePx": round(dz, 2)}

    iou0 = _view_ious(v0, f, refs, canvas, front_el, rng)
    report["orientation"] = "as_is"
    if auto_orient:
        rot = v0 * np.array([-1.0, -1.0, 1.0])  # 180 deg about Z: rigid, keeps handedness
        iou_r = _view_ious(rot, f, refs, canvas, front_el, rng)
        if np.mean(list(iou_r.values())) > np.mean(list(iou0.values())) + 0.03:
            v0, iou0 = rot, iou_r
            report["orientation"] = "rotated_180_z"
    report["iouBefore"] = {k: round(x * 100, 2) for k, x in iou0.items()}
    iou_start = dict(iou0)
    if proportions:
        v_p, prop_rep = match_proportions(v0, ref_masks)
        if prop_rep.get("applied"):
            iou_p = _view_ious(v_p, f, refs, canvas, front_el, rng)
            prop_rep["iouAfterScale"] = {k: round(x * 100, 2) for k, x in iou_p.items()}
            if np.mean(list(iou_p.values())) >= np.mean(list(iou0.values())) - 1e-4:
                v0, iou0 = v_p, iou_p
            else:
                prop_rep["applied"] = False
                prop_rep["reason"] = "did not improve silhouettes"
        report["proportions"] = prop_rep

    ei, ej = _edges(f, n)
    deg = (np.bincount(ei, minlength=n) + np.bincount(ej, minlength=n)).astype(np.float64)
    diag = float(np.linalg.norm(v0.max(0) - v0.min(0)))
    max_disp = max_disp_ratio * diag
    fixed = np.zeros(n, dtype=bool) if fixed_mask is None else np.asarray(fixed_mask, dtype=bool)
    # lattice mode: fixed pieces still contribute contour forces (they ride the field rigidly)
    free = ~fixed if mode == "vertex" else np.ones(n, dtype=bool)
    step = lr * diag
    lat = _Lattice(v0, cell_ratio=lattice_cell_ratio) if mode == "lattice" else None
    rigid_labels = _components(n, ei, ej, fixed) if (lat is not None and fixed.any()) else None
    if lat is not None:
        report["lattice"] = {"shape": list(lat.shape), "controlPoints": lat.n, "rigidPieces": int(len(np.unique(rigid_labels[rigid_labels >= 0]))) if rigid_labels is not None else 0}

    v = v0.copy()
    d_ctrl = np.zeros((lat.n, 3)) if lat is not None else None
    m_adam = np.zeros_like(d_ctrl) if lat is not None else np.zeros_like(v)
    b1 = 0.8
    best_v, best_iou, best_it = v.copy(), float(np.mean(list(iou0.values()))), 0
    history = []
    frames: dict[str, _Frame] = {}
    contour: dict[str, np.ndarray] = {}
    missing_pts: dict[str, np.ndarray] = {}
    it = 0
    for it in range(1, iters + 1):
        cy = 0.5 * (v[:, 1].min() + v[:, 1].max())
        if it == 1 or it % renorm_every == 0:
            ious = {}
            for k, r in refs.items():
                ab = _project(v, k, front_el, cy)
                frames[k] = _Frame(ab, canvas)
                px = frames[k].to_px(ab)
                sil = _rasterize(px, f, canvas, rng)
                ious[k] = _iou(r["mask"], sil)
                # outer contour vertices: within 2 px of the background around the current silhouette
                near_bg = _dilate(~sil, 2)
                xi = np.clip(np.floor(px[:, 0]).astype(np.int64), 0, canvas - 1)
                yi = np.clip(np.floor(px[:, 1]).astype(np.int64), 0, canvas - 1)
                contour[k] = np.nonzero(near_bg[yi, xi] & free)[0]
                b = r["bnd"]
                bx, by = b[:, 0].astype(np.int64), b[:, 1].astype(np.int64)
                miss = ~sil[by, bx]
                if dz > 0 and miss.any() and _ndi is not None:
                    gap = _ndi.distance_transform_edt(~sil)
                    miss &= gap[by, bx] > dz
                missing_pts[k] = b[miss]
            mean_iou = float(np.mean(list(ious.values())))
            history.append({"iter": it - 1, "meanIoU": round(mean_iou * 100, 2)})
            if mean_iou > best_iou + 1e-6:
                best_v, best_iou, best_it = v.copy(), mean_iou, it - 1
            if time.time() - t0 > time_budget_s:
                break
        grad = np.zeros_like(v)
        for k, r in refs.items():
            fr = frames[k]
            ab = _project(v, k, front_el, cy)
            px = fr.to_px(ab)
            g_px = np.zeros((n, 2), dtype=np.float64)
            # outside: E = d^2 for vertices outside the reference
            d = _bilinear(r["d"], px)
            out = d > max(0.5, dz)
            if out.any():
                g_px[out, 0] += 2.0 * d[out] * _bilinear(r["gx"], px[out])
                g_px[out, 1] += 2.0 * d[out] * _bilinear(r["gy"], px[out])
            # coverage: uncovered reference boundary pixels pull the nearest outer-contour vertex
            cidx = contour.get(k)
            mp = missing_pts.get(k)
            if cidx is not None and len(cidx) and mp is not None and len(mp):
                cp = px[cidx]
                bb = (cp * cp).sum(1)
                for s0 in range(0, len(mp), 1024):
                    q = mp[s0 : s0 + 1024].astype(np.float64)
                    d2 = (q * q).sum(1)[:, None] + bb[None, :] - 2.0 * q @ cp.T
                    j = d2.argmin(1)
                    diff = q - cp[j]
                    np.add.at(g_px, cidx[j], -2.0 * diff)
            grad += _back_grad(g_px * fr.s, k, front_el) / max(1, len(r["bnd"]))
        s_mean = float(np.mean([frames[k].s for k in refs]))
        nb = float(np.mean([len(r["bnd"]) for r in refs.values()]))
        if lat is not None:
            # data forces pulled back to the control grid, bending energy on the grid, grid-graph preconditioning
            g_c = lat.pull_back(grad)
            lap_c = _laplacian(d_ctrl, lat.ei, lat.ej, lat.deg)
            g_c += smooth_weight * 2.0 * _laplacian(lap_c, lat.ei, lat.ej, lat.deg) * s_mean * s_mean / max(1.0, nb) * (n / lat.n) * lattice_smooth
            grad = _precondition(g_c, lat.ei, lat.ej, lat.deg, 0.5 * precond_lambda, precond_iters)
        else:
            # Laplacian smoothness of the displacement, in the same pixel units as the data terms:
            # E_s = w * s^2 * sum |L d|^2 / n_boundary  (a 1 px kink costs about as much as w px of silhouette error)
            disp = v - v0
            lap = _laplacian(disp, ei, ej, deg)
            grad += smooth_weight * 2.0 * _laplacian(lap, ei, ej, deg) * s_mean * s_mean / max(1.0, nb)
            grad[~free] = 0.0
            grad = _precondition(grad, ei, ej, deg, precond_lambda, precond_iters)
            grad[~free] = 0.0
        # Momentum step normalised globally (keeps relative magnitudes: quiet regions stay put)
        m_adam = b1 * m_adam + (1 - b1) * grad
        gn = np.linalg.norm(m_adam, axis=1)
        moving = gn > 0
        if not moving.any():
            break
        ref_mag = float(np.percentile(gn[moving], 98)) + 1e-12
        decay = 0.5 * (1 + math.cos(math.pi * min(1.0, it / max(1, iters))))
        upd = m_adam / ref_mag
        un = np.linalg.norm(upd, axis=1)
        upd[un > 1.5] *= (1.5 / un[un > 1.5])[:, None]
        if lat is not None:
            d_ctrl = d_ctrl - step * (0.1 + 0.9 * decay) * upd
            dn = np.linalg.norm(d_ctrl, axis=1)  # vertex displacement is a convex mix: |d_v| <= max |D|
            over = dn > max_disp
            if over.any():
                d_ctrl[over] *= (max_disp / dn[over])[:, None]
            disp_v = lat.displace(d_ctrl)
            if rigid_labels is not None:
                disp_v = _rigid_ride(disp_v, rigid_labels)
            v = v0 + disp_v
        else:
            v = v - step * (0.1 + 0.9 * decay) * upd
            # bound the displacement so a bad reference cannot destroy the model
            disp = v - v0
            dn = np.linalg.norm(disp, axis=1)
            over = dn > max_disp
            if over.any():
                v[over] = v0[over] + disp[over] * (max_disp / dn[over])[:, None]
        if not np.isfinite(v).all():
            v = best_v.copy()
            break
    final_ious = _view_ious(best_v, f, refs, canvas, front_el, rng)
    # Keep the deformation only if it clearly beats the proportion-matched mesh: small IoU gains are mostly
    # rasterisation noise and come with real 3D drift (docs/FIDELITY.md, silhouette fit section)
    report["deformationKept"] = bool(np.mean(list(final_ious.values())) >= np.mean(list(iou0.values())) + min_gain_iou / 100.0)
    if not report["deformationKept"]:
        best_v, final_ious, best_it = v0.copy(), iou0, 0
    disp = np.linalg.norm(best_v - np.asarray(verts, dtype=np.float64), axis=1)
    report.update({
        "iouAfter": {k: round(x * 100, 2) for k, x in final_ious.items()},
        "meanIoUBefore": round(100 * float(np.mean(list(iou_start.values()))), 2),
        "meanIoUAfter": round(100 * float(np.mean(list(final_ious.values()))), 2),
        "bestIter": best_it,
        "itersRun": it,
        "maxDisplacementRatio": round(float(disp.max()) / max(diag, 1e-9), 4),
        "meanDisplacementRatio": round(float(disp.mean()) / max(diag, 1e-9), 5),
        "elapsedSec": round(time.time() - t0, 2),
        "history": history[-12:],
    })
    if report["orientation"] == "rotated_180_z":
        report["note"] = "mesh was rotated 180 degrees about Z to face the reference"
    return best_v, report


def fit_npz(mesh_npz: str, out_npz: str, ref_image_path: str, *, quadrants: dict[str, list[int]] | None = None, **kw: Any) -> dict[str, Any]:
    """File-level entry used by the Blender session pipeline (export_diff_geo -> fit -> apply_diff_geo)."""
    from .fidelity import load_reference_views

    with np.load(mesh_npz) as z:
        verts = z["verts"].astype(np.float64)
        faces = z["faces"].astype(np.int64) if "faces" in z.files else None
        rigid = z["rigid_mask"].astype(bool) if "rigid_mask" in z.files else None
    if faces is None or len(faces) == 0:
        return {"ok": False, "error": "mesh npz has no 'faces' (re-export with export_diff_geo include_faces=true)"}
    ref = load_reference_views(ref_image_path, quadrants)
    new_v, rep = fit_silhouettes(verts, faces, {k: ref[k][1] for k in ORTHO_VIEWS}, fixed_mask=rigid, **kw)
    np.savez_compressed(out_npz, verts=new_v.astype(np.float32))
    rep["ok"] = True
    rep["outVertsNpz"] = str(out_npz)
    return rep
