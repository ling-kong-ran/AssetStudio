"""Reference-fidelity scoring for 4-view (iso / top / front / side) 3D modeling.

The legacy blueprint score (`blueprint_vision.compute_dual_layer_diff` + the local CV critic) mixes geometry
with things a painted reference and a Cycles render can never share pixel-for-pixel (Sobel edges of linework,
raw RGB under different lighting, shading NCC) and then applies hard caps, so even a perfect model cannot reach
90 against a concept sheet. This module scores the three things separately and says how much the reference
itself allows:

  geometry    orthographic silhouettes (top / side / front): IoU, boundary F-score and symmetric contour
              Chamfer after aspect-preserving registration. Proportion errors count; drawing style does not.
  appearance  lighting-robust colour and shading similarity: CIELAB chroma distance, SSIM of normalised
              luminance, and (a, b) palette overlap.
  structure   topology of each silhouette (enclosed holes, separate pieces) and left/right symmetry.
  ceiling     the best geometry score ANY single 3D shape could reach against this reference: the visual
              hull carved from the three orthographic silhouettes, re-projected and scored like a model.
              AI-drawn 4-view sheets are often inconsistent between views; this puts a number on it.

Pure NumPy + Pillow (SciPy is used when present, only for speed).
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .blueprint_vision import _foreground_mask, _open_rgb, _split_4view_quadrants

try:  # optional accelerator; every caller has a NumPy fallback
    from scipy import ndimage as _ndi  # type: ignore
except Exception:  # pragma: no cover - depends on the environment
    _ndi = None

ORTHO_VIEWS = ("top", "side", "front")
ALL_VIEWS = ("iso", "top", "front", "side")

# Image axes of each orthographic view, matching the product's Blender cameras
# (bridges/blender_session_runner.py `_render_shots`, `_ortho_scale_for_view`):
#   top:   image x -> +Y (length), image y (down) -> +X (width)
#   side:  image x -> +Y (length), image y (down) -> -Z (height)
#   front: image x -> +X (width),  image y (down) -> -Z (height)
VIEW_AXES: dict[str, tuple[str, str]] = {"top": ("L", "W"), "side": ("L", "H"), "front": ("W", "H")}
AXES_LEGEND = {
    "top": "u: 0 -> 1 = -Y -> +Y (length); v: 0 -> 1 = -X -> +X (width)",
    "side": "u: 0 -> 1 = -Y -> +Y (length); v: 0 -> 1 = top -> bottom (+Z -> -Z)",
    "front": "u: 0 -> 1 = -X -> +X (width); v: 0 -> 1 = top -> bottom (+Z -> -Z)",
}

CANVAS = 512
PAD = 24

# Score weights. Calibrated with core_daemon/fidelity_benchmark.py on ground-truth models (see docs/FIDELITY.md).
GEOMETRY_WEIGHTS = {"iou": 0.45, "boundary_f": 0.35, "chamfer": 0.20}
BOUNDARY_TOL_FRAC = 0.01      # boundary F-score tolerance: 1% of the object's longer extent
CHAMFER_SCALE_PCT = 1.5       # chamfer term = exp(-chamfer% / 1.5)
APPEARANCE_WEIGHTS = {"chroma": 0.40, "shading": 0.40, "palette": 0.20}
OVERALL_WEIGHTS = {"geometry": 0.70, "appearance": 0.20, "structure": 0.10}
# How much each view counts. The iso panel is the only one that shows the 3D form (depth, rounding,
# what sits in front of what), so once it is rendered from a camera fitted to the reference it
# outweighs any single orthographic view.
VIEW_WEIGHTS = {"top": 0.2, "side": 0.2, "front": 0.2, "iso": 0.4}
# A view the model was built from (silhouette carved from it, texture projected from it, generator
# input) is matched largely by construction, so it is no evidence of fidelity: when the caller names
# its construction views, the headline scores only the other (held-out) views, like a train/test
# split, and the construction views become `constructionScore`, a sanity check that should be high.


# ---------------------------------------------------------------------------
# Small array helpers
# ---------------------------------------------------------------------------

def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    m = mask
    for _ in range(r):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return ~_erode(~mask, r)


def _boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~_erode(mask, 1)


def _points(mask: np.ndarray, max_pts: int = 4000) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if len(pts) > max_pts:
        idx = np.linspace(0, len(pts) - 1, max_pts).astype(np.int64)
        pts = pts[idx]
    return pts


def _nn_dist(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Distance from every point of `a` (N, 2) to its nearest point in `b` (M, 2)."""
    if len(a) == 0:
        return np.zeros(0, dtype=np.float32)
    if len(b) == 0:
        return np.full(len(a), 1e6, dtype=np.float32)
    out = np.empty(len(a), dtype=np.float32)
    bb = (b * b).sum(1)
    for i in range(0, len(a), chunk):
        aa = a[i : i + chunk]
        d2 = (aa * aa).sum(1)[:, None] + bb[None, :] - 2.0 * aa @ b.T
        out[i : i + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return out


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    out[ys0:ys1, xs0:xs1] = mask[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
    return out


def _shift_arr(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(arr)
    h, w = arr.shape[:2]
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    out[ys0:ys1, xs0:xs1] = arr[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / u if u else 1.0


def _components(mask: np.ndarray, min_px: int) -> list[np.ndarray]:
    """4-connected components (as boolean masks) with at least `min_px` pixels."""
    if not mask.any():
        return []
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        if n == 0:
            return []
        sizes = np.bincount(lab.ravel())
        return [lab == i for i in range(1, n + 1) if sizes[i] >= min_px]
    # NumPy fallback: iterative min-label propagation (fine at the <=256 px sizes used here)
    h, w = mask.shape
    lab = np.where(mask, np.arange(1, h * w + 1, dtype=np.int64).reshape(h, w), 0)
    big = np.int64(h * w + 10)
    for _ in range(h * w):
        p = np.pad(np.where(mask, lab, big), 1, mode="constant", constant_values=big)
        nb = np.minimum.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        new = np.where(mask, nb, 0)
        if np.array_equal(new, lab):
            break
        lab = new
    out = []
    for v in np.unique(lab[mask]):
        comp = lab == v
        if int(comp.sum()) >= min_px:
            out.append(comp)
    return out


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    im = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BILINEAR)
    return np.asarray(im) >= 128


# ---------------------------------------------------------------------------
# View loading & canvas registration
# ---------------------------------------------------------------------------

def _mask_from_image(im: Image.Image, is_ref: bool) -> tuple[np.ndarray, np.ndarray]:
    """RGB array + foreground mask. A meaningful alpha channel wins over background estimation."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = np.asarray(im.convert("RGBA"))
        alpha = rgba[:, :, 3]
        if alpha.min() < 250 and (alpha > 127).any():
            mask = alpha > 127
            # Composite onto the neutral studio background so colour terms never see black voids
            a = (alpha.astype(np.float32) / 255.0)[:, :, None]
            rgb = rgba[:, :, :3].astype(np.float32) * a + np.array([245.0, 246.0, 250.0]) * (1.0 - a)
            if _ndi is not None:  # drop stray specks (only worth it with the fast labeller)
                comps = _components(mask, max(4, int(mask.size * 0.0005)))
                if comps:
                    mask = np.logical_or.reduce(comps)
            return rgb.astype(np.uint8), mask
    rgb_im = im.convert("RGB")
    return np.asarray(rgb_im), _foreground_mask(rgb_im, is_ref=is_ref)


def load_view(image: str | Path | Image.Image, *, is_ref: bool) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(image, Image.Image):
        return _mask_from_image(image, is_ref)
    with Image.open(Path(image).expanduser()) as im:
        im.load()
        return _mask_from_image(im, is_ref)


def load_reference_views(ref_image_path: str | Path, quadrants: dict[str, list[int]] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split a 2x2 sheet (TL iso, TR top, BL front, BR side) into per-view (rgb, mask)."""
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_p}")
    with Image.open(ref_p) as im:
        im.load()
        sheet = im.copy()
    if sheet.mode not in ("RGB", "RGBA"):
        sheet = sheet.convert("RGBA" if "transparency" in sheet.info else "RGB")
    quads = _split_4view_quadrants(sheet, quadrants=quadrants)
    return {k: _mask_from_image(v, True) for k, v in quads.items()}


def _fit_canvas(rgb: np.ndarray | None, mask: np.ndarray, size: int = CANVAS, pad: int = PAD) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tight-crop the foreground and fit it, aspect preserved, centred in a size x size canvas."""
    canvas_rgb = np.full((size, size, 3), (245.0, 246.0, 250.0), dtype=np.float32)
    canvas_m = np.zeros((size, size), dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return canvas_rgb, canvas_m, {"empty": True, "bbox": [0, 0, 0, 0], "scale": 1.0}
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    sw, sh = x1 - x0, y1 - y0
    sc = (size - 2 * pad) / max(sw, sh)
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas_m[oy : oy + nh, ox : ox + nw] = _resize_mask(mask[y0:y1, x0:x1], (nw, nh))
    if rgb is not None:
        sub = Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1]).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
        canvas_rgb[oy : oy + nh, ox : ox + nw] = np.asarray(sub, dtype=np.float32)
    return canvas_rgb, canvas_m, {"empty": False, "bbox": [x0, y0, x1, y1], "scale": float(sc), "offset": [ox, oy], "aspect": round(sw / max(1, sh), 4)}


def _robust_box(mask: np.ndarray, q: float = 0.005) -> tuple[float, float, float, float]:
    """Bounding box of the central (1 - 2q) of the silhouette's pixel mass along each axis: an antenna,
    a cable or a stray speck moves the plain bbox a lot but these quantiles hardly at all."""
    ys, xs = np.nonzero(mask)
    x0, x1 = np.quantile(xs, [q, 1.0 - q])
    y0, y1 = np.quantile(ys, [q, 1.0 - q])
    return float(x0), float(x1) + 1.0, float(y0), float(y1) + 1.0


def _place(mask: np.ndarray, rgb: np.ndarray | None, scale: float, src_c: tuple[float, float], dst_c: tuple[float, float],
           size: int = CANVAS) -> tuple[np.ndarray, np.ndarray]:
    """Map a view onto the canvas with p -> (p - src_c) * scale + dst_c (mask, and rgb when given)."""
    canvas_m = np.zeros((size, size), dtype=bool)
    canvas_rgb = np.full((size, size, 3), (245.0, 246.0, 250.0), dtype=np.float32)
    ys, xs = np.nonzero(mask)
    if len(xs) < 1:
        return canvas_m, canvas_rgb
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    nw, nh = max(1, int(round((x1 - x0) * scale))), max(1, int(round((y1 - y0) * scale)))
    ox = int(round(dst_c[0] + (x0 - src_c[0]) * scale))
    oy = int(round(dst_c[1] + (y0 - src_c[1]) * scale))
    sub_m = _resize_mask(mask[y0:y1, x0:x1], (nw, nh))
    sub_rgb = None
    if rgb is not None:
        sub_rgb = np.asarray(Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1]).astype(np.uint8)).resize((nw, nh), Image.LANCZOS), dtype=np.float32)
    cx0, cy0 = max(0, ox), max(0, oy)
    cx1, cy1 = min(size, ox + nw), min(size, oy + nh)
    if cx1 <= cx0 or cy1 <= cy0:
        return canvas_m, canvas_rgb
    sx0, sy0 = cx0 - ox, cy0 - oy
    canvas_m[cy0:cy1, cx0:cx1] = sub_m[sy0 : sy0 + (cy1 - cy0), sx0 : sx0 + (cx1 - cx0)]
    if sub_rgb is not None:
        canvas_rgb[cy0:cy1, cx0:cx1] = sub_rgb[sy0 : sy0 + (cy1 - cy0), sx0 : sx0 + (cx1 - cx0)]
    return canvas_m, canvas_rgb


# Relative scale refinements tried around the robust-extent estimate (a sheet has no absolute scale)
REGISTRATION_SCALES = (1.0, 0.99, 1.01, 0.98, 1.02, 0.97, 1.03)


def _register(ref_m: np.ndarray, ren_m: np.ndarray, max_shift: int) -> tuple[int, int, float]:
    """Integer translation of the render mask that maximises IoU with the reference (coarse-to-fine)."""
    best = (0, 0, _iou(ref_m, ren_m))
    step = max(1, max_shift // 4)
    for dy in range(-max_shift, max_shift + 1, step):
        for dx in range(-max_shift, max_shift + 1, step):
            v = _iou(ref_m, _shift(ren_m, dx, dy))
            if v > best[2] + 1e-9:
                best = (dx, dy, v)
    cx, cy = best[0], best[1]
    for dy in range(cy - step + 1, cy + step):
        for dx in range(cx - step + 1, cx + step):
            if abs(dx) > max_shift or abs(dy) > max_shift:
                continue
            v = _iou(ref_m, _shift(ren_m, dx, dy))
            if v > best[2] + 1e-9:
                best = (dx, dy, v)
    return best


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _region_hints(err_mask: np.ndarray, kind: str, view: str, area_ref: int, size: int, top_n: int = 2) -> list[dict[str, Any]]:
    """Largest missing/excess regions, in normalised (u, v) canvas coordinates."""
    lo = 256 if size > 256 else size
    m = _resize_mask(err_mask, (lo, lo)) if lo != size else err_mask
    px_area = (size / lo) ** 2
    comps = _components(_erode(_dilate(m, 1), 1), max(4, int(area_ref * 0.002 / px_area)))
    comps.sort(key=lambda c: int(c.sum()), reverse=True)
    out = []
    size = lo
    for c in comps[:top_n]:
        ys, xs = np.nonzero(c)
        pct = 100.0 * len(xs) * px_area / max(1, area_ref)
        if pct < 0.4:
            continue
        out.append({
            "view": view,
            "kind": kind,
            "areaPct": round(pct, 2),
            "u": round(float(xs.mean()) / size, 3),
            "v": round(float(ys.mean()) / size, 3),
            "bboxUV": [round(float(xs.min()) / size, 3), round(float(ys.min()) / size, 3), round(float(xs.max()) / size, 3), round(float(ys.max()) / size, 3)],
        })
    return out


def score_geometry_masks(ref_mask: np.ndarray, ren_mask: np.ndarray, *, view: str = "", size: int = CANVAS, register: bool = True,
                         same_frame: bool = False) -> dict[str, Any]:
    """Silhouette geometry score (0-100) of one orthographic view.

    The reference is bbox-fitted to the canvas. The render (in its own pixel frame) is mapped onto
    it by the ratio of robust extents (`_robust_box`), then refined over REGISTRATION_SCALES and
    a +-2% shift for the best IoU, so a missing or extra thin protrusion costs only its own pixels
    instead of rescaling the whole silhouette. `same_frame=True`: both masks already share one
    pixel frame (e.g. the visual hull), so the reference's own transform is reused as is.
    """
    _, rm, rinfo = _fit_canvas(None, ref_mask, size)
    ren_empty = int(np.count_nonzero(ren_mask)) < 4
    if rinfo["empty"] or ren_empty:
        return {"score": 0.0, "iou": 0.0, "boundaryF": 0.0, "boundaryPrecision": 0.0, "boundaryRecall": 0.0, "chamferPct": 100.0,
                "chamferP95Pct": 100.0, "missingPct": 0.0 if rinfo["empty"] else 100.0, "excessPct": 0.0 if ren_empty else 100.0,
                "registrationShiftPx": [0, 0], "empty": True, "emptySide": "reference" if rinfo["empty"] else "render", "hints": []}
    extent = float(size - 2 * PAD)
    rx0, ry0 = rinfo["bbox"][0], rinfo["bbox"][1]
    rsc, (rox, roy) = rinfo["scale"], rinfo["offset"]
    dx = dy = 0
    reg_scale = 1.0
    if same_frame:
        place = (rsc, (float(rx0), float(ry0)), (float(rox), float(roy)))
        om, _ = _place(ren_mask, None, *place, size=size)
    else:
        rb, ob = _robust_box(ref_mask), _robust_box(ren_mask)
        s_rel = math.exp(0.5 * (math.log(max(1.0, rb[1] - rb[0]) / max(1.0, ob[1] - ob[0]))
                                + math.log(max(1.0, rb[3] - rb[2]) / max(1.0, ob[3] - ob[2]))))
        src_c = (0.5 * (ob[0] + ob[1]), 0.5 * (ob[2] + ob[3]))
        dst_c = ((0.5 * (rb[0] + rb[1]) - rx0) * rsc + rox, (0.5 * (rb[2] + rb[3]) - ry0) * rsc + roy)
        best: tuple[float, float, int, int, np.ndarray] | None = None
        for m in (REGISTRATION_SCALES if register else (1.0,)):
            om_m, _ = _place(ren_mask, None, rsc * s_rel * m, src_c, dst_c, size=size)
            if register:
                ddx, ddy, v = _register(rm, om_m, max(2, int(round(0.02 * size))))
            else:
                ddx, ddy, v = 0, 0, _iou(rm, om_m)
            if best is None or v > best[0] + 1e-9:
                best = (v, m, ddx, ddy, om_m)
        assert best is not None
        _, reg_scale, dx, dy, om = best
        om = _shift(om, dx, dy)
        place = (rsc * s_rel * reg_scale, src_c, dst_c)
    oys, oxs = np.nonzero(ren_mask)
    ren_aspect = round(float(oxs.max() - oxs.min() + 1) / max(1.0, float(oys.max() - oys.min() + 1)), 4)
    iou = _iou(rm, om)
    rb, ob = _points(_boundary(rm)), _points(_boundary(om))
    d_ob = _nn_dist(ob, rb)  # render boundary -> reference boundary
    d_rb = _nn_dist(rb, ob)
    tol = max(1.0, BOUNDARY_TOL_FRAC * extent)
    precision = float((d_ob <= tol).mean()) if len(d_ob) else 0.0
    recall = float((d_rb <= tol).mean()) if len(d_rb) else 0.0
    bf = 2 * precision * recall / max(1e-9, precision + recall)
    chamfer_px = 0.5 * (float(d_ob.mean()) + float(d_rb.mean()))
    chamfer_pct = 100.0 * chamfer_px / extent
    p95_pct = 100.0 * float(np.percentile(np.concatenate([d_ob, d_rb]), 95)) / extent
    chamfer_term = math.exp(-chamfer_pct / CHAMFER_SCALE_PCT)
    score = 100.0 * (GEOMETRY_WEIGHTS["iou"] * iou + GEOMETRY_WEIGHTS["boundary_f"] * bf + GEOMETRY_WEIGHTS["chamfer"] * chamfer_term)
    area_ref = int(rm.sum())
    missing = rm & ~om
    excess = om & ~rm
    hints = _region_hints(missing, "missing", view, area_ref, size) + _region_hints(excess, "excess", view, area_ref, size)
    return {
        "score": round(score, 2),
        "iou": round(iou * 100.0, 2),
        "boundaryF": round(bf * 100.0, 2),
        "boundaryPrecision": round(precision * 100.0, 2),
        "boundaryRecall": round(recall * 100.0, 2),
        "chamferPct": round(chamfer_pct, 3),
        "chamferP95Pct": round(p95_pct, 3),
        "missingPct": round(100.0 * int(missing.sum()) / max(1, area_ref), 2),
        "excessPct": round(100.0 * int(excess.sum()) / max(1, area_ref), 2),
        "refAspect": rinfo["aspect"],
        "renderAspect": ren_aspect,
        "aspectErrorPct": round(100.0 * abs(ren_aspect - rinfo["aspect"]) / max(1e-6, rinfo["aspect"]), 2),
        "registrationShiftPx": [dx, dy],
        "registrationScale": reg_scale,
        "hints": hints,
        "_canvas": (rm, om),
        "_placement": (place, (dx, dy)),
    }


# ---------------------------------------------------------------------------
# Appearance
# ---------------------------------------------------------------------------

def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = lin @ m.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    lab = np.empty_like(xyz)
    lab[..., 0] = 116 * f[..., 1] - 16
    lab[..., 1] = 500 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200 * (f[..., 1] - f[..., 2])
    return lab


def _box_mean(x: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    p = np.pad(x, r, mode="edge").astype(np.float64)
    cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    s = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return (s / (k * k)).astype(np.float32)


def _chroma_disk(rgb: np.ndarray) -> np.ndarray:
    """(s*cos h, s*sin h) from HSV: exactly invariant to a global intensity scale, sensitive to hue/saturation."""
    c = rgb.astype(np.float32)
    mx = c.max(-1)
    mn = c.min(-1)
    sat = np.where(mx > 8.0, (mx - mn) / np.maximum(mx, 1e-3), 0.0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    hue = np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b)
    return np.stack([sat * np.cos(hue), sat * np.sin(hue)], axis=-1)


def _grey_close(x: np.ndarray, r: int) -> np.ndarray:
    if _ndi is not None:
        return _ndi.grey_closing(x, size=(2 * r + 1, 2 * r + 1))
    p = np.pad(x, r, mode="edge")
    h, w = x.shape
    mx = np.max([p[dy : dy + h, dx : dx + w] for dy in range(2 * r + 1) for dx in range(2 * r + 1)], axis=0)
    p = np.pad(mx, r, mode="edge")
    return np.min([p[dy : dy + h, dx : dx + w] for dy in range(2 * r + 1) for dx in range(2 * r + 1)], axis=0)


def _thin_strokes(lab: np.ndarray, r: int = 2, delta: float = 10.0) -> np.ndarray:
    """Pixels on strokes at most ~2r px wide, dark (ink outlines, hatching) or light (grey lines over dark paint):
    grey closing fills dark strokes in, grey opening removes light ones."""
    l_ch = lab[..., 0].astype(np.float32)
    dark = (_grey_close(l_ch, r) - l_ch) > delta
    light = (l_ch + _grey_close(-l_ch, r)) > delta  # l - opening(l), opening(l) = -closing(-l)
    return dark | light


def score_appearance(ref_rgb: np.ndarray, ren_rgb: np.ndarray, overlap: np.ndarray) -> dict[str, Any]:
    """Lighting-robust appearance score (0-100) inside the registered silhouette overlap.

    Brightness is deliberately left out: under a painted reference it mixes albedo with lighting and cannot be
    attributed. It is reported (meanDeltaL) but not scored.
    """
    if int(overlap.sum()) < 64:
        return {"score": 0.0, "chroma": 0.0, "shading": 0.0, "palette": 0.0, "medianChromaDist": None}
    lab_r, lab_o = _srgb_to_lab(ref_rgb), _srgb_to_lab(ren_rgb)
    # Drawn outlines / hatching are a property of the drawing style, not of the model: leave them out of every term
    strokes = (_thin_strokes(lab_r) | _thin_strokes(lab_o)) & overlap
    full_overlap = overlap
    if int((overlap & ~strokes).sum()) >= max(64, int(0.5 * overlap.sum())):
        overlap = overlap & ~strokes
    # 1. Chroma: hue/saturation distance on the HSV colour disk (0 = same, 2 = opposite fully saturated hues),
    #    after matching the global saturation (tone mapping / paint style scale it uniformly)
    cd_r, cd_o = _chroma_disk(ref_rgb), _chroma_disk(ren_rgb)
    sat_r = float(np.median(np.sqrt((cd_r ** 2).sum(-1))[overlap]))
    sat_o = float(np.median(np.sqrt((cd_o ** 2).sum(-1))[overlap]))
    sat_gain = float(np.clip(sat_r / sat_o, 0.6, 1.67)) if sat_o > 0.02 and sat_r > 0.02 else 1.0
    cd_o = cd_o * sat_gain
    dist = np.sqrt(((cd_r - cd_o) ** 2).sum(-1))[overlap]
    med = float(np.median(dist))
    chroma = max(0.0, 1.0 - med / 0.30)
    # 2. Shading structure: SSIM contrast-structure term on per-image normalised luminance

    def _norm_l(lab: np.ndarray) -> np.ndarray:
        l_ch = lab[..., 0]
        mu, sd = float(l_ch[overlap].mean()), float(l_ch[overlap].std()) + 1e-3
        return np.where(overlap, (l_ch - mu) / sd, 0.0).astype(np.float32)

    x, y = _norm_l(lab_r), _norm_l(lab_o)
    r = 5
    mx, my = _box_mean(x, r), _box_mean(y, r)
    vx = np.maximum(_box_mean(x * x, r) - mx * mx, 0.0)
    vy = np.maximum(_box_mean(y * y, r) - my * my, 0.0)
    cxy = _box_mean(x * y, r) - mx * my
    c2 = 0.03
    cs_map = (2 * cxy + c2) / (vx + vy + c2)
    core = _erode(overlap, r)
    shading = float(np.clip(cs_map[core if core.any() else overlap].mean(), 0.0, 1.0))
    # 3. Palette overlap: histogram intersection on the colour disk
    bins = np.linspace(-1.0, 1.0, 17)
    h_r, _, _ = np.histogram2d(cd_r[..., 0][overlap], cd_r[..., 1][overlap], bins=[bins, bins])
    h_o, _, _ = np.histogram2d(cd_o[..., 0][overlap], cd_o[..., 1][overlap], bins=[bins, bins])
    palette = float(np.minimum(h_r / max(1.0, h_r.sum()), h_o / max(1.0, h_o.sum())).sum())
    score = 100.0 * (APPEARANCE_WEIGHTS["chroma"] * chroma + APPEARANCE_WEIGHTS["shading"] * shading + APPEARANCE_WEIGHTS["palette"] * palette)
    return {
        "score": round(score, 2),
        "chroma": round(chroma * 100.0, 2),
        "shading": round(shading * 100.0, 2),
        "palette": round(palette * 100.0, 2),
        "medianChromaDist": round(med, 4),
        "saturationGain": round(sat_gain, 3),
        "strokePixelsPct": round(100.0 * float(strokes.sum()) / max(1, int(full_overlap.sum())), 2),
        "meanDeltaL": round(float((lab_o[..., 0] - lab_r[..., 0])[overlap].mean()), 2),
    }


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def score_concept_view(reference: str | Path | Image.Image, rendered: str | Path | Image.Image) -> dict[str, Any]:
    """Single fitted camera. Keep registration identical across all three metrics."""
    ref, foreground = load_view(reference, is_ref=True)
    rgb, visible = load_view(rendered, is_ref=False)
    for name, mask in (("reference", foreground), ("render", visible)):
        if mask.sum() < 64 or mask.mean() > 0.97 or min(mask.shape) < 16:
            return {"score": None, "reason": f"unreliable {name} foreground"}
        if name == "render" and (mask[[0, -1], :].any() or mask[:, [0, -1]].any()):
            return {"score": None, "reason": "clipped render"}
    geometry = score_geometry_masks(foreground, visible, view="iso")
    if geometry.get("empty"):
        return {"score": None, "reason": "empty silhouette"}
    a, b = geometry.pop("_canvas")
    transform, (dx, dy) = geometry.pop("_placement")
    ref_canvas = _fit_canvas(ref, foreground)[0]
    placed = _place(visible, rgb, *transform)[1]
    appearance = score_appearance(ref_canvas, _shift_arr(placed, dx, dy), _erode(a & b, 3))
    structure = score_structure(a, b, "iso")
    metrics = {"geometry": geometry, "appearance": appearance, "structure": structure}
    total = sum(weight * metrics[key]["score"] for key, weight in OVERALL_WEIGHTS.items())
    if not math.isfinite(total):
        return {"score": None, "reason": "non-finite visual measurement"}
    # NumPy scalars cannot be serialized by the workflow checkpoint codec.
    return json.loads(json.dumps({"score": round(float(total), 2), "weights": OVERALL_WEIGHTS, **metrics},
                                 default=lambda v: v.item(), allow_nan=False))


def _fill(mask: np.ndarray) -> np.ndarray:
    if _ndi is not None:
        return _ndi.binary_fill_holes(mask)
    from .blueprint_vision import _exterior_flood_fill

    return mask | ~_exterior_flood_fill(~mask)


def _topology(mask: np.ndarray, size: int = 192) -> dict[str, Any]:
    """Significant pieces / enclosed holes and the hole area fraction (robust to segmentation noise)."""
    m = _resize_mask(mask, (size, size)) if mask.shape != (size, size) else mask
    area = int(m.sum())
    filled = _fill(m)
    f_area = max(1, int(filled.sum()))
    pieces = len(_components(m, max(6, int(0.005 * max(area, 1)))))
    holes = len(_components(filled & ~m, max(4, int(0.01 * f_area))))  # only holes >= 1% count; smaller ones live in holeFrac
    return {"pieces": pieces, "holes": holes, "holeFrac": (f_area - area) / f_area}


def _mirror_iou(mask: np.ndarray, axis: int) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return 0.0
    sub = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return _iou(sub, sub[::-1, :] if axis == 0 else sub[:, ::-1])


def score_structure(ref_m: np.ndarray, ren_m: np.ndarray, view: str) -> dict[str, Any]:
    tr, to = _topology(ref_m), _topology(ren_m)
    # up to 30% relative hole-area difference is drawing style (ink lines, anti-aliasing), beyond that it is geometry
    rel = abs(tr["holeFrac"] - to["holeFrac"]) / max(0.03, tr["holeFrac"], to["holeFrac"])
    hole_area = 1.0 - float(np.clip((rel - 0.3) / 0.7, 0.0, 1.0))
    terms = [hole_area, 1.0 / (1.0 + 0.5 * abs(tr["holes"] - to["holes"])), 1.0 / (1.0 + abs(tr["pieces"] - to["pieces"]))]
    sym = None
    if view in ("top", "front"):
        axis = 0 if view == "top" else 1  # top: width runs along image y; front: width runs along image x
        s_r, s_o = _mirror_iou(ref_m, axis), _mirror_iou(ren_m, axis)
        terms.append(max(0.0, 1.0 - 4.0 * abs(s_r - s_o)))
        sym = {"ref": round(s_r * 100, 2), "render": round(s_o * 100, 2)}
    return {
        "score": round(100.0 * float(np.mean(terms)), 2),
        "refHoles": tr["holes"],
        "renderHoles": to["holes"],
        "refHoleAreaPct": round(100.0 * tr["holeFrac"], 2),
        "renderHoleAreaPct": round(100.0 * to["holeFrac"], 2),
        "refPieces": tr["pieces"],
        "renderPieces": to["pieces"],
        "mirrorSymmetry": sym,
    }


# ---------------------------------------------------------------------------
# Reference self-consistency ceiling (visual hull)
# ---------------------------------------------------------------------------

def _bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(xs.max()) + 1.0, float(ys.min()), float(ys.max()) + 1.0


def _sample_mask(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, ss: int = 2, cell: float = 1.0) -> np.ndarray:
    """Area-sample a pixel mask at a grid of points (xs, ys broadcastable); `cell` = grid cell size in pixels."""
    h, w = mask.shape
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
    return acc / (ss * ss) >= 0.5


def _rows_meet(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For every row of `a` and every row of `b`: whether some column is set in both. Works on 64 columns at a time."""
    def words(mask: np.ndarray) -> np.ndarray:
        packed = np.packbits(mask, axis=1)
        return np.ascontiguousarray(np.pad(packed, ((0, 0), (0, -packed.shape[1] % 8)))).view(np.uint64)

    out = np.zeros((len(a), len(b)), dtype=bool)
    for left, right in zip(words(a).T, words(b).T):
        out |= (left[:, None] & right[None, :]) != 0
    return out


def hull_alignment(masks: dict[str, np.ndarray], *, grid: int = 160, search: bool = True, flip_margin: float = 0.02) -> dict[str, Any] | None:
    """Register the top / side / front silhouettes in one voxel frame and carve their visual hull.

    Returns None when a silhouette is missing. Grids are indexed [length, width, height]
    (world Y, X, Z); side and front keep the product camera conventions, top may be mirrored
    (`flip`). A mirror is only chosen when it beats the drawing as-is by `flip_margin` mean IoU,
    because a near-symmetric sheet fits both ways and the mirror would then be arbitrary.
    """
    for k in ORTHO_VIEWS:
        if k not in masks or int(np.asarray(masks[k]).sum()) < 16:
            return None
    bb = {k: _bbox(masks[k]) for k in ORTHO_VIEWS}
    ext = {k: (bb[k][1] - bb[k][0], bb[k][3] - bb[k][2]) for k in ORTHO_VIEWS}  # (image w, image h) in px
    # Log-space least squares: pixel extent = view scale * world extent; side view fixes the gauge.
    #   unknowns: lnL, lnW, lnH, ln s_top, ln s_front
    rows, rhs = [], []
    def _eq(c: list[float], val: float) -> None:
        rows.append(c)
        rhs.append(math.log(max(1.0, val)))
    _eq([1, 0, 0, 1, 0], ext["top"][0])    # top x = L
    _eq([0, 1, 0, 1, 0], ext["top"][1])    # top y = W
    _eq([1, 0, 0, 0, 0], ext["side"][0])   # side x = L
    _eq([0, 0, 1, 0, 0], ext["side"][1])   # side y = H
    _eq([0, 1, 0, 0, 1], ext["front"][0])  # front x = W
    _eq([0, 0, 1, 0, 1], ext["front"][1])  # front y = H
    sol, *_ = np.linalg.lstsq(np.array(rows, dtype=np.float64), np.array(rhs), rcond=None)
    # Closed loop W/L (top) * L/H (side) * H/W (front) must be 1 for any real object
    loop = (ext["top"][1] / ext["top"][0]) * (ext["side"][0] / ext["side"][1]) * (ext["front"][1] / ext["front"][0])
    aspect_err_pct = 100.0 * (math.exp(abs(math.log(max(1e-6, loop)))) - 1.0)
    L, W, H = (math.exp(sol[0]), math.exp(sol[1]), math.exp(sol[2]))
    scale = {"top": math.exp(sol[3]), "side": 1.0, "front": math.exp(sol[4])}
    vox = max(L, W, H) / float(grid)
    marg = 1.15
    nL, nW, nH = (max(4, int(math.ceil(d * marg / vox))) for d in (L, W, H))
    lc = (np.arange(nL) + 0.5 - nL / 2.0) * vox
    wc = (np.arange(nW) + 0.5 - nW / 2.0) * vox
    hc = (np.arange(nH) + 0.5 - nH / 2.0) * vox

    def _ctr(k: str) -> tuple[float, float]:
        return 0.5 * (bb[k][0] + bb[k][1]), 0.5 * (bb[k][2] + bb[k][3])

    # The search moves one axis at a time, so most trials sample only one of the three drawings again.
    @lru_cache(maxsize=1)
    def _top_grid(flip_l: bool, flip_w: bool, d_l: float, d_w: float) -> np.ndarray:
        cx, cy = _ctr("top")
        s = scale["top"]
        sl, sw = (-1.0 if flip_l else 1.0), (-1.0 if flip_w else 1.0)
        return _sample_mask(masks["top"], cx + sl * (lc[:, None] + d_l) * s, cy + sw * (wc[None, :] + d_w) * s, cell=vox * s)

    @lru_cache(maxsize=1)
    def _side_grid() -> np.ndarray:
        cx, cy = _ctr("side")
        s = scale["side"]
        return _sample_mask(masks["side"], cx + lc[:, None] * s, cy - hc[None, :] * s, cell=vox * s)

    @lru_cache(maxsize=1)
    def _front_grid(d_h: float) -> np.ndarray:
        cx, cy = _ctr("front")
        s = scale["front"]
        return _sample_mask(masks["front"], cx + wc[:, None] * s, cy - (hc[None, :] + d_h) * s, cell=vox * s)

    def _grids(flip_l: bool, flip_w: bool, d_l: float, d_w: float, d_h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _top_grid(flip_l, flip_w, d_l, d_w), _side_grid(), _front_grid(d_h)

    def _carve(T: np.ndarray, S: np.ndarray, F: np.ndarray) -> tuple[float, dict[str, float], tuple[np.ndarray, np.ndarray, np.ndarray]]:
        # Projections of the hull V[l, w, h] = T[l, w] & S[l, h] & F[w, h], without building V.
        Tp, Sp, Fp = T & _rows_meet(S, F), S & _rows_meet(T, F.T), F & _rows_meet(T.T, S.T)
        ious = {"top": _iou(T, Tp), "side": _iou(S, Sp), "front": _iou(F, Fp)}
        return float(np.mean(list(ious.values()))), ious, (Tp, Sp, Fp)

    best: dict[str, Any] | None = None
    flips = [(a, b) for a in (False, True) for b in (False, True)] if search else [(False, False)]
    for fl, fw in flips:
        T, S, F = _grids(fl, fw, 0.0, 0.0, 0.0)
        m, ious, proj = _carve(T, S, F)
        cand = {"mean": m, "ious": ious, "flip": (fl, fw), "shift": [0.0, 0.0, 0.0], "masks": (T, S, F), "proj": proj}
        if best is None or m > best["mean"] + (flip_margin if best["flip"] == (False, False) else 1e-9):
            best = cand
    assert best is not None
    if search:
        shift = [0.0, 0.0, 0.0]
        span = max(2, int(round(0.04 * grid)))
        for _round in range(2):
            for ax in range(3):
                for step in range(-span, span + 1):
                    trial = list(shift)
                    trial[ax] = step * vox
                    if trial == shift:
                        continue
                    T, S, F = _grids(best["flip"][0], best["flip"][1], *trial)
                    m, ious, proj = _carve(T, S, F)
                    if m > best["mean"] + 1e-6:
                        best.update({"mean": m, "ious": ious, "shift": trial, "masks": (T, S, F), "proj": proj})
                        shift = trial
    best.update({
        "vox": vox, "dims": (L, W, H), "scale": scale, "aspectErrPct": aspect_err_pct,
        "centers": (lc, wc, hc),
    })
    return best


def reference_ceiling(masks: dict[str, np.ndarray], *, grid: int = 160, search: bool = True,
                      top_front: str = "left") -> dict[str, Any]:
    """Visual-hull consistency of the three orthographic silhouettes and the resulting geometry ceiling."""
    if top_front not in ("left", "down"):
        raise ValueError("top_front must be left or down")
    # The shared voxel solver expects the front at screen left. Keep annotations in the input frame.
    if top_front == "down" and "top" in masks:
        masks = {**masks, "top": np.rot90(masks["top"], -1)}
    best = hull_alignment(masks, grid=grid, search=search)
    if best is None:
        missing = next(k for k in ORTHO_VIEWS if k not in masks or int(np.asarray(masks[k]).sum()) < 16)
        return {"available": False, "reason": f"missing or empty {missing} silhouette"}
    vox, aspect_err_pct = best["vox"], best["aspectErrPct"]
    L, W, H = best["dims"]
    T, S, F = best["masks"]
    Tp, Sp, Fp = best["proj"]
    pairs = {"top": (T.T, Tp.T), "side": (S.T[::-1], Sp.T[::-1]), "front": (F.T[::-1], Fp.T[::-1])}  # back to image orientation
    if top_front == "down":
        pairs["top"] = tuple(np.rot90(m) for m in pairs["top"])
    per_view: dict[str, Any] = {}
    for k, (ref_g, hull_g) in pairs.items():
        g = score_geometry_masks(ref_g, hull_g, view=k, register=False, same_frame=True)
        g.pop("_canvas", None)
        per_view[k] = {
            "hullIoU": round(best["ious"][k] * 100.0, 2),
            "ceilingScore": g["score"],
            "unsupportedPct": round(100.0 * float((ref_g & ~hull_g).sum()) / max(1, int(ref_g.sum())), 2),
            "hints": g["hints"][:2],
        }
    ceiling = float(np.mean([v["ceilingScore"] for v in per_view.values()]))
    worst = min(per_view, key=lambda k: per_view[k]["ceilingScore"])
    if ceiling >= 95.0:
        verdict = "consistent"
        msg = f"三视图互相自洽，几何上限约 {ceiling:.1f} 分。"
    elif ceiling >= 88.0:
        verdict = "minor_inconsistency"
        msg = f"三视图有轻微不一致，几何上限约 {ceiling:.1f} 分；偏差最大的是 {worst} 视图。"
    else:
        verdict = "inconsistent"
        msg = (f"三视图互相矛盾，任何单一 3D 形状的几何分都到不了 {ceiling:.0f} 以上；"
               f"偏差最大的是 {worst} 视图（{per_view[worst]['unsupportedPct']:.1f}% 的轮廓无法被另外两视图支撑），建议先修参考图。")
    return {
        "available": True,
        "geometryCeiling": round(ceiling, 2),
        "verdict": verdict,
        "summary": msg,
        "crossViewAspectErrorPct": round(aspect_err_pct, 2),
        "dimensionsRatio": {"length": 1.0, "width": round(W / L, 4), "height": round(H / L, 4)},
        "flips": {"topLengthMirrored": bool(best["flip"][0]), "frontWidthMirrored": bool(best["flip"][1])},
        "alignShiftVoxels": [round(s / vox, 2) for s in best["shift"]],
        "perView": per_view,
        "worstView": worst,
        "_hull": pairs,
    }


# ---------------------------------------------------------------------------
# Full report
# ---------------------------------------------------------------------------

def _overlay(rm: np.ndarray, om: np.ndarray) -> np.ndarray:
    img = np.full(rm.shape + (3,), 24, dtype=np.uint8)
    img[rm & om] = (70, 150, 90)
    img[rm & ~om] = (230, 60, 60)    # missing (in reference, not in model)
    img[~rm & om] = (60, 210, 230)   # excess (in model, not in reference)
    return img


def _compose_sheet(rows: list[tuple], out_path: Path, tile: int = 384) -> None:
    columns = len(rows[0]) - 2 if rows else 0
    if columns <= 0 or any(len(row) != columns + 2 for row in rows):
        raise ValueError("Each comparison row must have a label, one image per column and a caption.")
    sheet = Image.new("RGB", (tile * columns, tile * len(rows) + 4), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for i, (label, *pictures, caption) in enumerate(rows):
        for j, arr in enumerate(pictures):
            sheet.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((tile, tile), Image.LANCZOS), (j * tile, i * tile))
        draw.rectangle((0, i * tile, tile * columns, i * tile + 18), fill=(18, 20, 26))
        draw.text((6, i * tile + 3), f"{label}: {caption}", fill=(255, 220, 120))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, compress_level=1)


def fidelity_report(
    ref_image_path: str | Path,
    render_views: dict[str, str | Path],
    *,
    quadrants: dict[str, list[int]] | None = None,
    include_iso_appearance: bool = False,
    iso_camera_fitted: bool = False,
    construction_views: list[str] | tuple[str, ...] | None = None,
    with_ceiling: bool = True,
    ceiling: dict[str, Any] | None = None,
    out_sheet_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score model renders (iso/top/front/side image paths) against a 2x2 4-view reference sheet.

    `iso_camera_fitted=True`: the iso render comes from a camera fitted to the reference iso panel
    (blender_session fit_iso_camera), so iso is scored like the other views and weighted VIEW_WEIGHTS.
    `construction_views`: the views the model was built from. When some scored view is not among them,
    geometry/appearance/structure/overall cover only those held-out views and `constructionScore`
    reports the rest. `ceiling` takes a cached `reference_check` result for
    this reference so repeated audits skip the hull.
    """
    ref = load_reference_views(ref_image_path, quadrants)
    ren = {k: load_view(p, is_ref=False) for k, p in render_views.items() if p and Path(p).is_file()}
    ortho = [k for k in ORTHO_VIEWS if k in ren]
    if not ortho:
        raise ValueError("render_views needs at least one of top / side / front")
    iso_scored = bool(iso_camera_fitted) and "iso" in ren and "iso" in ref
    views = ortho + (["iso"] if iso_scored else [])
    built_from = {str(v).lower() for v in (construction_views or [])}
    per_view: dict[str, Any] = {}
    sheet_rows = []
    hints: list[dict[str, Any]] = []
    for k in views:
        r_rgb, r_m = ref[k]
        o_rgb, o_m = ren[k]
        g = score_geometry_masks(r_m, o_m, view=k)
        rm_c, om_c = g.pop("_canvas", (None, None)) if not g.get("empty") else (None, None)
        placement = g.pop("_placement", None)
        if rm_c is None or placement is None:
            per_view[k] = {"geometry": g, "appearance": {"score": 0.0}, "structure": {"score": 0.0}}
            continue
        rc_rgb, _, _ = _fit_canvas(r_rgb, r_m)
        (p_scale, p_src, p_dst), (dx, dy) = placement
        _, oc_rgb = _place(o_m, o_rgb, p_scale, p_src, p_dst)
        oc_rgb = _shift_arr(oc_rgb, dx, dy)
        overlap = _erode(rm_c & om_c, 3)
        a = score_appearance(rc_rgb, oc_rgb, overlap)
        s = score_structure(rm_c, om_c, k)
        per_view[k] = {"geometry": g, "appearance": a, "structure": s}
        if k != "iso":  # hint u/v follow the orthographic axes legend
            hints.extend(g["hints"])
        sheet_rows.append((k, rc_rgb, oc_rgb, _overlay(rm_c, om_c), f"geo {g['score']:.1f} IoU {g['iou']:.1f} BF {g['boundaryF']:.1f} | app {a['score']:.1f} | struct {s['score']:.1f}"))
    iso_info = None
    if "iso" in ren and "iso" in ref and not iso_scored:
        rc_rgb, rm_c, _ = _fit_canvas(*ref["iso"])
        oc_rgb, om_c, _ = _fit_canvas(*ren["iso"])
        iso_info = {"silhouetteIoU": round(_iou(rm_c, om_c) * 100.0, 2), "note": "perspective view: informational only, not in the geometry score"}
        if include_iso_appearance:
            iso_info["appearance"] = score_appearance(rc_rgb, oc_rgb, _erode(rm_c & om_c, 3))
    def _view_overall(k: str) -> float:
        pv = per_view[k]
        return (OVERALL_WEIGHTS["geometry"] * pv["geometry"]["score"] + OVERALL_WEIGHTS["appearance"] * pv["appearance"]["score"]
                + OVERALL_WEIGHTS["structure"] * pv["structure"]["score"])

    for k in views:
        per_view[k]["role"] = ("construction" if k in built_from else "held_out") if built_from else "unspecified"
        per_view[k]["overall"] = round(_view_overall(k), 2)
    held = [k for k in views if per_view[k]["role"] == "held_out"]
    built = [k for k in views if per_view[k]["role"] == "construction"]
    headline = held or views

    def _wmean(part: str, ks: list[str]) -> float:
        return float(sum(VIEW_WEIGHTS[k] * per_view[k][part]["score"] for k in ks) / sum(VIEW_WEIGHTS[k] for k in ks))

    weights = {k: VIEW_WEIGHTS[k] / sum(VIEW_WEIGHTS[v] for v in headline) for k in headline}
    g_all, a_all, s_all = _wmean("geometry", headline), _wmean("appearance", headline), _wmean("structure", headline)
    if iso_info and "appearance" in iso_info:  # legacy: unfitted iso appearance as an extra equal-weight term
        a_all = (a_all * len(headline) + iso_info["appearance"]["score"]) / (len(headline) + 1)
    overall = OVERALL_WEIGHTS["geometry"] * g_all + OVERALL_WEIGHTS["appearance"] * a_all + OVERALL_WEIGHTS["structure"] * s_all
    g_ortho = float(np.mean([per_view[k]["geometry"]["score"] for k in ortho]))
    report: dict[str, Any] = {
        "schema": "assetstudio.fidelity.v2",
        "geometryScore": round(g_all, 2),
        "appearanceScore": round(a_all, 2),
        "structureScore": round(s_all, 2),
        "structureScope": "silhouette_only",
        "structureNote": "仅比较投影中的孔洞、连通区域和对称性。请用 delivery_audit 检查 GLB 的网格和轴心。",
        "overallScore": round(overall, 2),
        "orthoGeometryScore": round(g_ortho, 2),
        "isoScored": iso_scored,
        "heldOutViews": held,
        "constructionViews": built,
        "constructionScore": round(sum(VIEW_WEIGHTS[k] * per_view[k]["overall"] for k in built) / sum(VIEW_WEIGHTS[k] for k in built), 2) if built else None,
        "worstGeometryView": min(views, key=lambda k: per_view[k]["geometry"]["score"]),
        "weights": {"overall": OVERALL_WEIGHTS, "geometry": GEOMETRY_WEIGHTS, "appearance": APPEARANCE_WEIGHTS,
                    "views": {k: round(w, 4) for k, w in weights.items()}},
        "perView": per_view,
        "iso": iso_info,
        "axesLegend": AXES_LEGEND,
    }
    if with_ceiling or ceiling is not None:
        if ceiling is not None:
            ceil, hull_pairs = {k: v for k, v in ceiling.items() if k != "_hull"}, None
        else:
            ceil = reference_ceiling({k: ref[k][1] for k in ORTHO_VIEWS})
            hull_pairs = ceil.pop("_hull", None)
        report["reference"] = ceil
        if ceil.get("available"):
            c = float(ceil["geometryCeiling"])
            report["geometryVsCeiling"] = round(min(100.0, 100.0 * g_ortho / max(1e-6, c)), 2)  # the ceiling is orthographic
            if hull_pairs:
                for k in ORTHO_VIEWS:
                    ref_g, hull_g = hull_pairs[k]
                    if k in per_view:
                        _, a_m, _ = _fit_canvas(None, ref_g)
                        _, b_m, _ = _fit_canvas(None, hull_g)
                        sheet_rows.append((f"{k}-hull", np.dstack([a_m * 220.0] * 3), np.dstack([b_m * 220.0] * 3), _overlay(a_m, b_m), f"reference self-consistency {per_view_ceiling(ceil, k):.1f}"))
    hints.sort(key=lambda h: h["areaPct"], reverse=True)
    report["hints"] = hints[:10]
    report["summary"] = _summary(report)
    if out_sheet_path:
        out_p = Path(out_sheet_path)
        _compose_sheet(sheet_rows, out_p)
        report["sheetPath"] = str(out_p)
    return report


def per_view_ceiling(ceil: dict[str, Any], k: str) -> float:
    return float(((ceil.get("perView") or {}).get(k) or {}).get("ceilingScore") or 0.0)


def _summary(rep: dict[str, Any]) -> str:
    parts = [f"几何 {rep['geometryScore']:.1f} / 外观 {rep['appearanceScore']:.1f} / 轮廓结构 {rep['structureScore']:.1f}，综合 {rep['overallScore']:.1f}。"]
    if rep.get("isoScored"):
        iso = rep["perView"]["iso"]
        parts.append(f"斜视图（相机已对齐参考）几何 {iso['geometry']['score']:.1f} / 外观 {iso['appearance']['score']:.1f}。")
    if rep.get("heldOutViews"):
        parts.append(f"以上只计模型没见过的视图（{'、'.join(rep['heldOutViews'])}）；"
                     f"建模所用视图（{'、'.join(rep['constructionViews'])}）自洽度 {rep['constructionScore']:.1f}，不计入综合。")
    ref = rep.get("reference") or {}
    if ref.get("available"):
        parts.append(f"参考图几何上限 {ref['geometryCeiling']:.1f}（{ref['verdict']}），三视图几何达到上限的 {rep.get('geometryVsCeiling', 0):.1f}%。")
    w = rep["worstGeometryView"]
    wg = rep["perView"][w]["geometry"]
    parts.append(f"最差视图 {w}：IoU {wg['iou']:.1f}，缺失 {wg['missingPct']:.1f}%，多余 {wg['excessPct']:.1f}%，轮廓平均偏差 {wg['chamferPct']:.2f}%。")
    return "".join(parts)


def reference_check(ref_image_path: str | Path, *, quadrants: dict[str, list[int]] | None = None,
                    out_sheet_path: str | Path | None = None, top_front: str = "left") -> dict[str, Any]:
    """Consistency gate for a 4-view reference sheet, run before any modeling."""
    ref = load_reference_views(ref_image_path, quadrants)
    ceil = reference_ceiling({k: ref[k][1] for k in ORTHO_VIEWS}, top_front=top_front)
    pairs = ceil.pop("_hull", None)
    if out_sheet_path and pairs:
        rows = []
        for k in ORTHO_VIEWS:
            ref_g, hull_g = pairs[k]
            _, a_m, _ = _fit_canvas(None, ref_g)
            _, b_m, _ = _fit_canvas(None, hull_g)
            rows.append((k, np.dstack([a_m * 220.0] * 3), np.dstack([b_m * 220.0] * 3), _overlay(a_m, b_m), f"ceiling {per_view_ceiling(ceil, k):.1f}  red = not supported by the other two views"))
        _compose_sheet(rows, Path(out_sheet_path))
        ceil["sheetPath"] = str(out_sheet_path)
    return ceil


# ---------------------------------------------------------------------------
# Session construction-view tracking (M3: append-only, never shrinkable)
# ---------------------------------------------------------------------------

_CONSTRUCTION_FILENAME = "construction.json"
CONSTRUCTION_VIEWS = ("top", "bottom", "side", "right", "left", "front", "back", "iso")
_CONSTRUCTION_VIEW_ORDER = {v: i for i, v in enumerate(CONSTRUCTION_VIEWS)}


def normalize_construction_views(views: list[str] | tuple[str, ...] | set[str] | None) -> list[str]:
    seen: list[str] = []
    for raw in views or ():
        name = str(raw).strip().lower()
        if name not in _CONSTRUCTION_VIEW_ORDER:
            raise ValueError(f"Unsupported construction view '{raw}'; expected one of {list(CONSTRUCTION_VIEWS)}")
        if name not in seen:
            seen.append(name)
    seen.sort(key=lambda k: _CONSTRUCTION_VIEW_ORDER[k])
    return seen


def load_construction_record(session_dir: str | Path) -> dict[str, Any]:
    """Read `<session_dir>/construction.json` if present."""
    p = Path(session_dir) / _CONSTRUCTION_FILENAME
    if not p.is_file():
        return {"views": [], "events": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{_CONSTRUCTION_FILENAME} must be a JSON object")
    return {
        "views": normalize_construction_views(data.get("views") or []),
        "events": list(data.get("events") or []),
    }


def load_construction_views(session_dir: str | Path) -> list[str]:
    return load_construction_record(session_dir)["views"]


def record_construction_views(
    session_dir: str | Path,
    op: str,
    views: list[str] | tuple[str, ...] | set[str],
) -> list[str]:
    """Union `views` into `<session_dir>/construction.json` (append-only; never removes views)."""
    norm = normalize_construction_views(views)
    if not norm:
        return load_construction_views(session_dir)
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    rec = load_construction_record(sdir)
    merged = normalize_construction_views(list(rec["views"]) + norm)
    events = list(rec["events"])
    events.append({"op": str(op), "views": norm, "ts": round(time.time(), 3)})
    p = sdir / _CONSTRUCTION_FILENAME
    tmp = sdir / f"{_CONSTRUCTION_FILENAME}.tmp"
    tmp.write_text(json.dumps({"views": merged, "events": events}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return merged


def merge_construction_views(
    session_dir: str | Path | None,
    caller_views: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[str]:
    """Return union of session-recorded views and caller-supplied views (caller cannot strip recorded views)."""
    recorded = load_construction_views(session_dir) if session_dir is not None else []
    return normalize_construction_views(list(recorded) + list(caller_views or ()))
