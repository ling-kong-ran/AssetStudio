"""Agent-painted flat surface preparation, validation, tiling, map derivation, and triplanar sampling.

Pure Python + NumPy (uses PIL if available, or Blender image loader inside Blender).
Implements the `painted_surface` layer pipeline:
  1. Inspect raw sample: reject borders/frames, isolated objects on a background, cast shadows,
     and perspective/oblique distortion with explicit diagnostic reasons.
  2. Delight: remove large-scale brightness and colour-temperature lighting gradients in linear space.
  3. Tile: seam-aware minimum-error boundary quilting (Efros-Freeman DP cut + narrow multi-band
     luminance blend) across both horizontal and vertical wrap seams.
  4. Verify tiling: confirm wrap-edge discontinuity matches interior micro-texture steps.
  5. Derive periodic height (for tangent normals) and roughness maps.
  6. Sample seamlessly in 3D part-local object space scaled by `real_world_size_m`.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np


class PaintedSurfaceRejectedError(ValueError):
    """Raised when a raw agent-supplied material sample fails inspection or tiling verification."""

    def __init__(self, reasons: list[str], metrics: dict[str, Any] | None = None):
        self.reasons = list(reasons)
        self.metrics = dict(metrics or {})
        super().__init__("Painted surface sample rejected: " + "; ".join(self.reasons))


# ---------------------------------------------------------------------------
# Color space & image I/O helpers (no mandatory PIL dependency inside Blender)
# ---------------------------------------------------------------------------

def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    a = np.clip(srgb.astype(np.float32), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4)).astype(np.float32)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    a = np.clip(lin.astype(np.float32), 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1.0 / 2.4) - 0.055).astype(np.float32)


def load_image_srgb(path: str | Path, *, max_dim: int = 1024) -> np.ndarray:
    """Load an image file as float32 sRGB array (H, W, 3) in [0, 1]."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Painted surface image not found: {p}")
    try:
        from PIL import Image

        with Image.open(p) as im:
            im = im.convert("RGB")
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.float32) / np.float32(255.0)
            return np.clip(arr, 0.0, 1.0)
    except ImportError:
        import bpy

        im = bpy.data.images.load(str(p), check_existing=False)
        try:
            w, h = int(im.size[0]), int(im.size[1])
            px = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(px)
            arr = px.reshape(h, w, 4)[::-1, :, :3].copy()
            if max(h, w) > max_dim:
                step = max(1, int(math.ceil(max(h, w) / float(max_dim))))
                arr = arr[::step, ::step, :].copy()
            return np.clip(arr, 0.0, 1.0)
        finally:
            bpy.data.images.remove(im)


# ---------------------------------------------------------------------------
# Fast pure-NumPy Gaussian blur (reflect or periodic wrap)
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    s = max(float(sigma), 0.5)
    rad = max(1, int(math.ceil(s * 2.5)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / s) ** 2)
    k /= k.sum()
    return k.astype(np.float32)


def gaussian_blur(arr: np.ndarray, sigma: float, *, periodic: bool = False) -> np.ndarray:
    """Separable 2D Gaussian blur for (H, W) or (H, W, C) float32 arrays."""
    s = float(sigma)
    if s < 0.4:
        return arr.astype(np.float32, copy=True)
    # Use FFT for large sigmas (fast & exact!)
    h, w = arr.shape[:2]
    is_2d = arr.ndim == 2
    x = arr[:, :, None].astype(np.float32) if is_2d else arr.astype(np.float32)
    if s >= 6.0:
        if periodic:
            fy = np.fft.fftfreq(h).astype(np.float32)
            fx = np.fft.rfftfreq(w).astype(np.float32)
            g = np.exp(-2.0 * (math.pi ** 2) * (s ** 2) * (fy[:, None] ** 2 + fx[None, :] ** 2))
            out = np.empty_like(x)
            for c in range(x.shape[2]):
                out[:, :, c] = np.fft.irfft2(np.fft.rfft2(x[:, :, c]) * g, s=(h, w)).real
        else:
            # Mirror-pad to avoid wraparound artifacts for non-periodic blur
            pad = min(max(h, w) - 1, int(math.ceil(s * 2.5)))
            xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            hp, wp = xp.shape[:2]
            fy = np.fft.fftfreq(hp).astype(np.float32)
            fx = np.fft.rfftfreq(wp).astype(np.float32)
            g = np.exp(-2.0 * (math.pi ** 2) * (s ** 2) * (fy[:, None] ** 2 + fx[None, :] ** 2))
            out = np.empty_like(x)
            for c in range(x.shape[2]):
                full = np.fft.irfft2(np.fft.rfft2(xp[:, :, c]) * g, s=(hp, wp)).real
                out[:, :, c] = full[pad : pad + h, pad : pad + w]
        return out[:, :, 0] if is_2d else out

    k = _gaussian_kernel_1d(s)
    rad = len(k) // 2
    mode = "wrap" if periodic else "reflect"
    # Horizontal pass
    xp = np.pad(x, ((0, 0), (rad, rad), (0, 0)), mode=mode)
    tmp = np.zeros_like(x)
    for i, wv in enumerate(k):
        tmp += xp[:, i : i + w, :] * wv
    # Vertical pass
    tp = np.pad(tmp, ((rad, rad), (0, 0), (0, 0)), mode=mode)
    out = np.zeros_like(x)
    for i, wv in enumerate(k):
        out += tp[i : i + h, :, :] * wv
    return out[:, :, 0] if is_2d else out


def _luminance_linear(lin_rgb: np.ndarray) -> np.ndarray:
    return (
        lin_rgb[:, :, 0] * np.float32(0.2126)
        + lin_rgb[:, :, 1] * np.float32(0.7152)
        + lin_rgb[:, :, 2] * np.float32(0.0722)
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Raw Sample Inspection (Reject borders, objects, cast shadows, perspective)
# ---------------------------------------------------------------------------

def measure_illumination_gradient(srgb: np.ndarray) -> dict[str, float]:
    """Measure large-scale luminance and colour drift across image quadrants."""
    lin = _srgb_to_linear(srgb)
    h, w = lin.shape[:2]
    sig = max(8.0, 0.14 * min(h, w))
    smooth_lin = gaussian_blur(lin, sig, periodic=False)
    smooth_y = _luminance_linear(smooth_lin)
    mean_y = max(float(smooth_y.mean()), 1e-4)
    p95 = float(np.percentile(smooth_y, 95.0))
    p05 = float(np.percentile(smooth_y, 5.0))
    rel_range = (p95 - p05) / mean_y

    # Colour cast drift across 4 quadrants (normalised chromaticity)
    hm, wm = h // 2, w // 2
    quads = [
        smooth_lin[:hm, :wm].mean(axis=(0, 1)),
        smooth_lin[:hm, wm:].mean(axis=(0, 1)),
        smooth_lin[hm:, :wm].mean(axis=(0, 1)),
        smooth_lin[hm:, wm:].mean(axis=(0, 1)),
    ]
    chromas = [q / max(float(q.sum()), 1e-4) for q in quads]
    chroma_drift = max(float(np.linalg.norm(chromas[i] - chromas[j])) for i in range(4) for j in range(i + 1, 4))
    return {
        "lumaRelRange": round(rel_range, 4),
        "chromaDrift": round(chroma_drift, 4),
        "meanLuma": round(mean_y, 4),
    }


def _check_borders_and_objects(srgb: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Detect picture frames/borders or an isolated object sitting on a uniform background."""
    reasons: list[str] = []
    h, w = srgb.shape[:2]
    b = max(3, int(round(min(h, w) * 0.045)))
    top = srgb[:b, :, :]
    bot = srgb[h - b :, :, :]
    left = srgb[:, :b, :]
    right = srgb[:, w - b :, :]
    border_px = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3), left.reshape(-1, 3), right.reshape(-1, 3)], axis=0)
    inner = srgb[b * 2 : h - b * 2, b * 2 : w - b * 2, :]
    if inner.size == 0:
        return ["Sample image is too small"], {}

    inner_std = float(inner.std())
    edge_stds = [float(s.std()) for s in (top, bot, left, right)]
    edge_means = [s.mean(axis=(0, 1)) for s in (top, bot, left, right)]
    inner_mean = inner.mean(axis=(0, 1))
    edge_steps = [float(np.linalg.norm(em - inner_mean)) for em in edge_means]

    # 1. Explicit solid frame/border on 2+ sides (very low std in outer strip + step vs interior)
    uniform_border_sides = sum(
        1 for st, step in zip(edge_stds, edge_steps) if st < 0.025 and step > 0.14
    )
    # Also detect sharp rectangular frame line right at strip boundary (e.g. thin 2-6% frame)
    row_jump = float(np.max(np.abs(np.diff(srgb[: b * 2, b : w - b, :].mean(axis=1), axis=0)).mean(axis=1))) if b * 2 < h else 0.0
    col_jump = float(np.max(np.abs(np.diff(srgb[b : h - b, : b * 2, :].mean(axis=0), axis=0)).mean(axis=1))) if b * 2 < w else 0.0

    # 2. Isolated object on uniform background: all 4 outer edges agree closely with one uniform colour
    border_med = np.median(border_px, axis=0)
    border_dist = np.linalg.norm(border_px - border_med[None, :], axis=-1)
    border_uniform_frac = float((border_dist < 0.065).mean())
    inner_dist = np.linalg.norm(inner.reshape(-1, 3) - border_med[None, :], axis=-1)
    inner_fg_frac = float((inner_dist > 0.16).mean())
    inner_bg_frac = float((inner_dist < 0.065).mean())

    has_isolated_object = (
        border_uniform_frac > 0.88
        and inner_fg_frac > 0.14
        and inner_std > max(float(border_px.std()) * 2.2, 0.05)
        and (inner_bg_frac < 0.85)
    )
    has_border_frame = (uniform_border_sides >= 2) or (
        uniform_border_sides >= 1 and max(row_jump, col_jump) > 0.22 and inner_std > 0.03
    )

    if has_isolated_object:
        reasons.append(
            f"Sample appears to show an isolated object on a uniform background "
            f"(borderUniform={border_uniform_frac:.2f}, interiorForeground={inner_fg_frac:.2f}); "
            "provide a wall-to-wall flat surface sample."
        )
    elif has_border_frame:
        reasons.append(
            f"Sample has a visible border or frame margin (uniformSides={uniform_border_sides}, "
            f"edgeJump={max(row_jump, col_jump):.2f}); crop or regenerate without borders."
        )

    return reasons, {
        "borderUniformFrac": round(border_uniform_frac, 4),
        "interiorFgFrac": round(inner_fg_frac, 4),
        "uniformBorderSides": int(uniform_border_sides),
        "borderEdgeJump": round(max(row_jump, col_jump), 4),
    }


def _check_cast_shadows(srgb: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Detect localized, high-contrast cast shadows (not fine seams/stripes or smooth light falloff)."""
    reasons: list[str] = []
    h, w = srgb.shape[:2]
    lin = _srgb_to_linear(srgb)
    y = _luminance_linear(lin)

    # Smooth at medium scale (~4.5% of image) so fine texture/planks/stripes average out,
    # while a cast shadow blob stays dark with a distinct shadow edge!
    sig_med = max(4.0, 0.042 * min(h, w))
    ym = gaussian_blur(y, sig_med, periodic=False)
    p85 = float(np.percentile(ym, 85.0))
    p15 = float(np.percentile(ym, 15.0))
    if p85 < 0.03:
        return reasons, {"shadowAreaFrac": 0.0, "shadowContrast": 0.0, "shadowEdgeSharpness": 0.0}

    # Dark shadow mask: spatially smoothed region dropping sharply below 48% of lit level
    thresh = p85 * 0.48
    dark = ym < thresh
    dark_frac = float(dark.mean())

    # Check if the dark region is a coherent localized shadow (low perimeter-to-area compactness
    # AND steep gradient right along the shadow boundary vs smooth illumination gradient!)
    gy, gx = np.gradient(ym)
    gmag = np.hypot(gx, gy)
    med_grad = max(float(np.median(gmag)), 1e-5)

    # Boundary band of the dark region
    if 0.04 <= dark_frac <= 0.65:
        p = np.pad(dark, 2, mode="edge")
        dil = (
            p[2:-2, 2:-2] | p[:-4, 2:-2] | p[4:, 2:-2] | p[2:-2, :-4] | p[2:-2, 4:]
            | p[1:-3, 1:-3] | p[3:-1, 3:-1] | p[1:-3, 3:-1] | p[3:-1, 1:-3]
        )
        ero = p[2:-2, 2:-2] & p[:-4, 2:-2] & p[4:, 2:-2] & p[2:-2, :-4] & p[2:-2, 4:]
        boundary = dil & (~ero)
        # Connected compactness: a smooth linear ramp has low boundary gradient relative to dynamic range;
        # a cast shadow has a sharp cliff at its umbra/penumbra boundary!
        b_grad = float(np.percentile(gmag[boundary], 80.0)) if boundary.any() else 0.0
        # Expected gradient of a smooth linear ramp spanning (p85 - p15) over width W is (p85 - p15) / W
        ramp_grad = max((p85 - p15) / float(max(h, w)), 1e-5)
        cliff_ratio = b_grad / ramp_grad

        # Also verify the dark region isn't just periodic stripes (count spatial transitions across rows & cols)
        row_trans = float(np.abs(np.diff(dark.astype(np.int8), axis=1)).sum()) / float(h)
        col_trans = float(np.abs(np.diff(dark.astype(np.int8), axis=0)).sum()) / float(w)
        max_trans = max(row_trans, col_trans)
        # Periodic stripes/checkerboards have >= 3.5 transitions per scanline on average;
        # a cast shadow blob or diagonal shadow has <= 2.4 transitions per scanline!
        shadow_contrast = (p85 - float(ym[dark].mean())) / max(p85, 1e-4)

        is_cast_shadow = (
            shadow_contrast > 0.56
            and cliff_ratio > 2.6
            and (b_grad / med_grad) > 2.2
            and max_trans < 2.6
        )
    else:
        cliff_ratio = 0.0
        shadow_contrast = 0.0
        max_trans = 0.0
        is_cast_shadow = False

    if is_cast_shadow:
        reasons.append(
            f"Sample contains a localized cast shadow (darkArea={dark_frac:.2f}, "
            f"contrast={shadow_contrast:.2f}, edgeCliff={cliff_ratio:.2f}); "
            "regenerate under flat, diffuse, shadow-free lighting."
        )

    return reasons, {
        "shadowAreaFrac": round(dark_frac, 4),
        "shadowContrast": round(shadow_contrast, 4),
        "shadowEdgeCliff": round(cliff_ratio, 3),
        "shadowScanTransitions": round(max_trans, 3),
    }


def _check_perspective(srgb: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Detect oblique/perspective distortion via monotonic foreshortening & converging line angles."""
    reasons: list[str] = []
    h, w = srgb.shape[:2]
    y = _luminance_linear(_srgb_to_linear(srgb))
    ys = gaussian_blur(y, 1.0, periodic=False)
    gy, gx = np.gradient(ys)
    gmag = np.hypot(gx, gy)
    if float(gmag.mean()) < 0.008:
        return reasons, {"foreshorteningRatio": 1.0, "angleConvergenceDeg": 0.0}

    # 1. Compare orientation of near-vertical edges (gradient near 0/180 deg) between left & right halves,
    #    and near-horizontal edges (gradient near 90 deg) between top & bottom halves.
    #    This works even when a surface has a 2D grid (both horizontal AND vertical lines).
    ang_full = np.degrees(np.arctan2(gy, gx)) % 180.0  # [0, 180)
    strong = gmag > float(np.percentile(gmag, 70.0))

    def _mean_tilt_in_sector(ang_arr: np.ndarray, mag_arr: np.ndarray, mask_arr: np.ndarray, center: float, half_w: float) -> tuple[float, float]:
        # Signed offset from `center` in [-90, 90)
        delta = ((ang_arr - center + 90.0) % 180.0) - 90.0
        sel = mask_arr & (np.abs(delta) <= half_w)
        w_sum = float(mag_arr[sel].sum())
        tot_w = max(float(mag_arr[mask_arr].sum()), 1e-8)
        if w_sum < tot_w * 0.12:
            return 0.0, 0.0
        mean_tilt = float((delta[sel] * mag_arr[sel]).sum() / w_sum)
        return mean_tilt, w_sum / tot_w

    wm, hm = w // 2, h // 2
    # Vertical lines have gradient near 0 deg (or 180 deg)
    tl, wl = _mean_tilt_in_sector(ang_full[:, :wm], gmag[:, :wm], strong[:, :wm], 0.0, 42.0)
    tr, wr = _mean_tilt_in_sector(ang_full[:, wm:], gmag[:, wm:], strong[:, wm:], 0.0, 42.0)
    conv_lr = abs(tl - tr) if (min(wl, wr) > 0.15 and (tl * tr < 0.0 or abs(tl - tr) > 14.0)) else 0.0

    # Horizontal lines have gradient near 90 deg
    tt, wt = _mean_tilt_in_sector(ang_full[:hm, :], gmag[:hm, :], strong[:hm, :], 90.0, 42.0)
    tb, wb = _mean_tilt_in_sector(ang_full[hm:, :], gmag[hm:, :], strong[hm:, :], 90.0, 42.0)
    conv_tb = abs(tt - tb) if (min(wt, wb) > 0.15 and (tt * tb < 0.0 or abs(tt - tb) > 14.0)) else 0.0
    conv_deg = max(conv_lr, conv_tb)

    # 2. Monotonic foreshortening across 4 horizontal bands (top->bottom) and 4 vertical bands (left->right)
    def _mean_freq_axis(strip: np.ndarray, axis: int) -> float:
        s = strip - strip.mean(axis=axis, keepdims=True)
        spec = np.abs(np.fft.rfft(s, axis=axis)) ** 2
        freqs = np.fft.rfftfreq(s.shape[axis])
        p = spec.mean(axis=1) if axis == 0 else spec.mean(axis=0)
        p[0] = 0.0
        tot = float(p.sum())
        return float((p * freqs).sum() / tot) if tot > 1e-9 else 0.0

    q_h = max(12, h // 4)
    q_w = max(12, w // 4)
    fbands_y = [_mean_freq_axis(ys[i * q_h : (i + 1) * q_h, :], axis=1) for i in range(4)]
    fbands_x = [_mean_freq_axis(ys[:, i * q_w : (i + 1) * q_w], axis=0) for i in range(4)]

    def _mono_ratio(vals: list[float]) -> tuple[float, bool]:
        if min(vals[0], vals[-1]) < 0.005:
            return 1.0, False
        ratio = max(vals[0], vals[-1]) / max(min(vals[0], vals[-1]), 1e-4)
        inc = all(vals[i] <= vals[i + 1] * 1.06 for i in range(3))
        dec = all(vals[i] >= vals[i + 1] * 0.94 for i in range(3))
        return ratio, (inc or dec)

    r_tb, mono_tb = _mono_ratio(fbands_y)
    r_lr, mono_lr = _mono_ratio(fbands_x)
    foreshort = max(r_tb, r_lr)
    is_mono_fore = (mono_tb and r_tb > 1.75) or (mono_lr and r_lr > 1.75)

    is_perspective = (
        (conv_deg > 12.0 and foreshort > 1.20)
        or (conv_deg > 18.0)
        or is_mono_fore
    )
    if is_perspective:
        reasons.append(
            f"Sample shows perspective distortion (angleConvergence={conv_deg:.1f} deg, "
            f"foreshorteningRatio={foreshort:.2f}); provide a flat, front-on orthographic sample."
        )

    return reasons, {
        "foreshorteningRatio": round(foreshort, 3),
        "angleConvergenceDeg": round(conv_deg, 2),
    }


def inspect_raw_sample(srgb: np.ndarray) -> dict[str, Any]:
    """Run all raw-sample rejection checks. Returns `{passed, reasons, metrics}`."""
    if srgb.ndim != 3 or srgb.shape[2] != 3 or min(srgb.shape[:2]) < 32:
        return {"passed": False, "reasons": ["Sample must be an RGB image at least 32x32 pixels"], "metrics": {}}
    r_bo, m_bo = _check_borders_and_objects(srgb)
    r_sh, m_sh = _check_cast_shadows(srgb)
    r_pe, m_pe = _check_perspective(srgb)
    m_gr = measure_illumination_gradient(srgb)
    reasons = [*r_bo, *r_sh, *r_pe]
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {**m_bo, **m_sh, **m_pe, **m_gr},
    }


# ---------------------------------------------------------------------------
# 2. Residual Lighting Removal (Delighting)
# ---------------------------------------------------------------------------

def delight_sample(srgb: np.ndarray) -> np.ndarray:
    """Remove large-scale brightness and colour-temperature gradients while preserving local texture."""
    lin = _srgb_to_linear(srgb)
    h, w = lin.shape[:2]
    sig = max(10.0, 0.16 * min(h, w))

    # Large-scale per-channel illumination estimate
    illum_rgb = gaussian_blur(lin, sig, periodic=False)
    illum_y = _luminance_linear(illum_rgb)
    mean_rgb = lin.mean(axis=(0, 1))
    mean_y = max(float(illum_y.mean()), 1e-4)

    # Full luminance flattening + gentle colour-cast flattening (0.72) so surface colour stays true
    luma_gain = mean_y / np.maximum(illum_y, np.float32(max(mean_y * 0.22, 0.02)))
    luma_gain = np.clip(luma_gain, 0.35, 3.0)

    chroma_ratio = (mean_rgb[None, None, :] / np.maximum(mean_y, 1e-4)) / np.maximum(
        illum_rgb / np.maximum(illum_y[:, :, None], np.float32(0.02)),
        np.float32(0.15),
    )
    chroma_gain = np.float32(1.0) + (np.clip(chroma_ratio, 0.55, 1.8) - np.float32(1.0)) * np.float32(0.72)

    out_lin = lin * luma_gain[:, :, None] * chroma_gain
    # Preserve original global linear mean luminance (prevent overall brightening/darkening)
    out_y = max(float(_luminance_linear(np.clip(out_lin, 0.0, 1.0)).mean()), 1e-4)
    out_lin = np.clip(out_lin * np.float32(mean_y / out_y), 0.0, 1.0)
    return _linear_to_srgb(out_lin)


# ---------------------------------------------------------------------------
# 3. Seam-Aware Minimum-Error Quilting Tiling & Verification
# ---------------------------------------------------------------------------

def _min_error_vertical_cut(cost: np.ndarray) -> np.ndarray:
    """Dynamic programming minimum-cost vertical seam path `x[y]` through (H, W_band) cost map."""
    h, wb = cost.shape
    dp = cost.astype(np.float64, copy=True)
    back = np.zeros((h, wb), dtype=np.int32)
    for y in range(1, h):
        prev = dp[y - 1]
        for x in range(wb):
            lo = max(0, x - 1)
            hi = min(wb, x + 2)
            idx = lo + int(np.argmin(prev[lo:hi]))
            dp[y, x] += prev[idx]
            back[y, x] = idx
    path = np.zeros(h, dtype=np.int32)
    path[h - 1] = int(np.argmin(dp[h - 1]))
    for y in range(h - 2, -1, -1):
        path[y] = back[y + 1, path[y + 1]]
    return path


def _quilt_seam_horizontal(img: np.ndarray, overlap_frac: float = 0.24) -> np.ndarray:
    """Eliminate the horizontal wrap seam via shift + unrolled-center patch with dual min-error DP cuts.

    Chooses a low-gradient interior cut column in the middle third so crisp vertical features (such
    as stripes or plank seams) are never parked directly on the wrap boundary.
    """
    h, w, _ = img.shape
    ov = max(12, min(w // 3, int(round(w * overlap_frac))))
    if ov % 2 == 1:
        ov += 1
    ho = ov // 2

    # Find the quietest (minimum 1-px horizontal step) column in the safe interior [ho+4 .. w-ho-4]
    col_steps = np.abs(np.diff(img, axis=1)).mean(axis=(0, 2))  # (w-1,)
    lo_s = max(ho + 4, w // 3)
    hi_s = min(w - ho - 4, (2 * w) // 3)
    if hi_s > lo_s:
        pivot = int(lo_s + int(np.argmin(col_steps[lo_s:hi_s])))
    else:
        pivot = w // 2
    # Shift by (w - pivot) so the original wrap seam (x=0/w-1) lands at x = w - pivot,
    # and the quiet interior column `pivot` becomes the new wrap boundary x = 0 / w-1!
    shift = w - pivot
    shifted = np.roll(img, shift=shift, axis=1)
    seam_x = shift
    # Ensure seam_x has enough room on both sides for the overlap strip
    if seam_x - ho < 0 or seam_x + ho > w:
        shift = w // 2
        shifted = np.roll(img, shift=shift, axis=1)
        seam_x = shift

    # Grab a clean, seamless patch from the original unrolled image centered at `pivot` (or middle)
    p_center = max(ho, min(w - ho, pivot))
    patch = img[:, p_center - ho : p_center + ho, :]
    bg = shifted[:, seam_x - ho : seam_x + ho, :]

    band = max(4, ov // 3)
    diff_sq = np.sum((bg - patch) ** 2, axis=-1)
    g_bg = np.abs(np.diff(bg, axis=1, prepend=bg[:, :1, :])).sum(axis=-1)
    g_pt = np.abs(np.diff(patch, axis=1, prepend=patch[:, :1, :])).sum(axis=-1)
    cost = diff_sq + 0.35 * ((g_bg - g_pt) ** 2)

    cut_l = _min_error_vertical_cut(cost[:, :band])
    cut_r = _min_error_vertical_cut(cost[:, ov - band :]) + (ov - band)

    xs = np.arange(ov, dtype=np.float32)[None, :]
    feather = np.float32(2.2)
    m_l = np.clip((xs - cut_l[:, None] + feather) / (2.0 * feather), 0.0, 1.0)
    m_r = np.clip((cut_r[:, None] - xs + feather) / (2.0 * feather), 0.0, 1.0)
    mask = (m_l * m_r)[:, :, None]

    out = shifted.copy()
    out[:, seam_x - ho : seam_x + ho, :] = bg * (np.float32(1.0) - mask) + patch * mask
    # Keep the quiet `pivot` column on the wrap boundary x = 0 / w-1!
    return out


def make_tileable(srgb: np.ndarray, *, overlap_frac: float = 0.24) -> np.ndarray:
    """Make an RGB surface sample tile seamlessly in both X and Y via minimum-error quilting."""
    # First stitch horizontal wrap seam, then transpose to stitch vertical wrap seam identically
    tx = _quilt_seam_horizontal(srgb.astype(np.float32), overlap_frac=overlap_frac)
    ty = _quilt_seam_horizontal(np.transpose(tx, (1, 0, 2)), overlap_frac=overlap_frac)
    return np.clip(np.transpose(ty, (1, 0, 2)), 0.0, 1.0).astype(np.float32)


def verify_tileable(srgb: np.ndarray) -> dict[str, Any]:
    """Verify whether an RGB sample tiles seamlessly across both horizontal and vertical wrap seams."""
    arr = srgb.astype(np.float32)
    # 1-pixel wrap step vs interior 1-pixel step
    edge_x = float(np.abs(arr[:, -1, :] - arr[:, 0, :]).mean())
    edge_y = float(np.abs(arr[-1, :, :] - arr[0, :, :]).mean())
    int_x = float(np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean())
    int_y = float(np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean())

    # Also compare 2-pixel band mean across seam to catch low-frequency tone jumps
    band_x = float(np.abs(arr[:, -2:, :].mean(axis=1) - arr[:, :2, :].mean(axis=1)).mean())
    band_y = float(np.abs(arr[-2:, :, :].mean(axis=0) - arr[:2, :, :].mean(axis=0)).mean())

    ratio_x = edge_x / max(int_x, 0.015)
    ratio_y = edge_y / max(int_y, 0.015)
    max_ratio = max(ratio_x, ratio_y)
    max_edge = max(edge_x, edge_y, band_x, band_y)

    passed = (max_ratio <= 2.0) and (max_edge <= 0.11)
    return {
        "passed": bool(passed),
        "edgeDiffX": round(edge_x, 4),
        "edgeDiffY": round(edge_y, 4),
        "interiorDiffX": round(int_x, 4),
        "interiorDiffY": round(int_y, 4),
        "seamRatioX": round(ratio_x, 3),
        "seamRatioY": round(ratio_y, 3),
        "maxSeamRatio": round(max_ratio, 3),
        "maxEdgeDiff": round(max_edge, 4),
    }


# ---------------------------------------------------------------------------
# 4. Periodic Height & Roughness Map Derivation
# ---------------------------------------------------------------------------

def derive_height_and_roughness(
    tileable_srgb: np.ndarray,
    *,
    roughness_min: float = 0.25,
    roughness_max: float = 0.78,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive 100%-periodic height [-1, 1] and roughness [r_min, r_max] maps from a prepared surface."""
    rmin = float(np.clip(min(roughness_min, roughness_max), 0.03, 0.98))
    rmax = float(np.clip(max(roughness_min, roughness_max), 0.03, 0.98))
    lin = _srgb_to_linear(tileable_srgb)
    y = _luminance_linear(lin)
    h, w = y.shape
    sig_macro = max(6.0, 0.045 * min(h, w))
    sig_micro = max(1.5, 0.010 * min(h, w))

    # Light denoise (sigma=1.0) suppresses 1-px image-generator micro-grain on smooth painted steel
    # while keeping every real seam, rivet, wood pore, brush stroke, and ice fracture razor sharp.
    y_clean = gaussian_blur(y, 1.0, periodic=True)
    y_macro = gaussian_blur(y_clean, sig_macro, periodic=True)
    y_micro = gaussian_blur(y_clean, max(2.2, sig_micro), periodic=True)

    # Combine medium relief (planks/panels/bevels) + fine micro-relief (grain/pores/scratches)
    hp_med = y_clean - y_macro
    hp_fine = y_clean - y_micro
    raw_h = hp_med * np.float32(0.76) + hp_fine * np.float32(0.24)
    # Use a noise-aware floor (0.045) so smooth painted steel plates stay smooth rather than boosting 1% noise to full bump!
    scale = max(float(np.percentile(np.abs(raw_h), 97.0)), 0.045)
    height = np.clip(raw_h / np.float32(scale), -1.0, 1.0).astype(np.float32)

    # Roughness: dark recessed crevices + high micro-detail variance -> rougher; raised smooth regions -> smoother
    var_local = gaussian_blur(hp_fine * hp_fine, max(2.0, sig_micro * 1.5), periodic=True)
    std_local = np.sqrt(np.maximum(var_local, 0.0))
    std_norm = np.clip(std_local / max(float(np.percentile(std_local, 95.0)), 1e-4), 0.0, 1.0)
    crevice = np.clip((np.float32(0.15) - height) * np.float32(0.85), 0.0, 1.0)
    rough_t = np.clip(std_norm * np.float32(0.55) + crevice * np.float32(0.45), 0.0, 1.0)
    rough = (np.float32(rmin) + rough_t * np.float32(rmax - rmin)).astype(np.float32)
    return height, np.clip(rough, 0.03, 0.98).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Full Preparation Pipeline (with content-hash cache)
# ---------------------------------------------------------------------------

_PREP_CACHE: dict[tuple[str, float, float], dict[str, Any]] = {}


def prepare_painted_surface(
    image_or_path: str | Path | np.ndarray,
    *,
    roughness_min: float = 0.25,
    roughness_max: float = 0.78,
    max_dim: int = 512,
    strict: bool = True,
) -> dict[str, Any]:
    """Validate, delight, quilt-tile, verify tiling, and derive height/roughness for a flat material sample."""
    if isinstance(image_or_path, np.ndarray):
        raw_srgb = np.clip(image_or_path.astype(np.float32), 0.0, 1.0)
        cache_key = None
    else:
        p = Path(image_or_path).resolve()
        hsh = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else str(p)
        cache_key = (f"{p}:{hsh}:{max_dim}", round(float(roughness_min), 4), round(float(roughness_max), 4))
        if cache_key in _PREP_CACHE:
            return _PREP_CACHE[cache_key]
        raw_srgb = load_image_srgb(p, max_dim=max_dim)

    insp = inspect_raw_sample(raw_srgb)
    if strict and not insp["passed"]:
        raise PaintedSurfaceRejectedError(insp["reasons"], insp["metrics"])

    grad_before = measure_illumination_gradient(raw_srgb)
    tile_before = verify_tileable(raw_srgb)

    delighted_srgb = delight_sample(raw_srgb)
    grad_after = measure_illumination_gradient(delighted_srgb)

    tiled_srgb = make_tileable(delighted_srgb)
    tile_after = verify_tileable(tiled_srgb)
    if strict and not tile_after["passed"]:
        raise PaintedSurfaceRejectedError(
            [
                f"Prepared painted surface failed tiling check "
                f"(seamRatio={tile_after['maxSeamRatio']:.2f}, edgeDiff={tile_after['maxEdgeDiff']:.3f})"
            ],
            {"inspection": insp["metrics"], "tilingAfter": tile_after},
        )

    height, roughness = derive_height_and_roughness(
        tiled_srgb, roughness_min=roughness_min, roughness_max=roughness_max
    )
    res = {
        "raw_srgb": raw_srgb,
        "delighted_srgb": delighted_srgb,
        "tiled_srgb": tiled_srgb,
        "tiled_linear": _srgb_to_linear(tiled_srgb),
        "height": height,
        "roughness": roughness,
        "inspection": insp,
        "gradientBefore": grad_before,
        "gradientAfter": grad_after,
        "tilingBefore": tile_before,
        "tilingAfter": tile_after,
    }
    if cache_key is not None:
        _PREP_CACHE[cache_key] = res
    return res


# ---------------------------------------------------------------------------
# 6. Seamless Object-Space Triplanar Sampling (Bilinear Periodic Wrap)
# ---------------------------------------------------------------------------

def _sample_periodic_2d(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinearly sample a periodic 2D texture (H, W) or (H, W, C) at arbitrary float coords (u, v)."""
    h, w = tex.shape[:2]
    fu = np.mod(u, np.float32(1.0)) * np.float32(w)
    fv = np.mod(v, np.float32(1.0)) * np.float32(h)
    x0 = np.floor(fu).astype(np.int32) % w
    y0 = np.floor(fv).astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    dx = (fu - np.floor(fu)).astype(np.float32)
    dy = (fv - np.floor(fv)).astype(np.float32)
    if tex.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - dx) + c10 * dx) * (1.0 - dy) + (c01 * (1.0 - dx) + c11 * dx) * dy


def sample_painted_surface_triplanar(
    prepared: dict[str, Any],
    pos_dir: np.ndarray,
    nor_dir: np.ndarray,
    *,
    real_world_size_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample prepared `(rgb_linear, height, roughness)` in an explicit 3D direction basis.

    `pos_dir` and `nor_dir` are expressed in the layer's orthonormal `(e_dir, e_perp, e_normal)`
    frame (metres, relative to part centroid), where the swatch's image UP axis aligns with
    `+e_dir` and image RIGHT aligns with `+e_perp`. Zero UV seam artifacts by construction.
    """
    inv_sz = np.float32(1.0 / max(float(real_world_size_m), 1e-3))
    p = pos_dir.astype(np.float32) * inv_sz

    an = np.power(np.abs(nor_dir.astype(np.float32)) + np.float32(1e-5), np.float32(6.0))
    w = an / np.maximum(an.sum(axis=-1, keepdims=True), np.float32(1e-8))

    rgb_t = prepared["tiled_linear"]
    ht_t = prepared["height"]
    rg_t = prepared["roughness"]

    # Plane 0 (front/back, normal along e_normal): image RIGHT = +e_perp, image UP = +e_dir (image row v = -p_d)
    u0, v0 = p[:, 1], -p[:, 0]
    # Plane 1 (sides, normal along e_perp): image RIGHT = +e_normal, image UP = +e_dir
    u1, v1 = p[:, 2], -p[:, 0]
    # Plane 2 (caps, normal along e_dir): image RIGHT = +e_perp, image DOWN = -e_normal
    u2, v2 = p[:, 1], -p[:, 2]

    w0 = w[:, 2]
    w1 = w[:, 1]
    w2 = w[:, 0]

    rgb = (
        _sample_periodic_2d(rgb_t, u0, v0) * w0[:, None]
        + _sample_periodic_2d(rgb_t, u1, v1) * w1[:, None]
        + _sample_periodic_2d(rgb_t, u2, v2) * w2[:, None]
    )
    ht = (
        _sample_periodic_2d(ht_t, u0, v0) * w0
        + _sample_periodic_2d(ht_t, u1, v1) * w1
        + _sample_periodic_2d(ht_t, u2, v2) * w2
    )
    rg = (
        _sample_periodic_2d(rg_t, u0, v0) * w0
        + _sample_periodic_2d(rg_t, u1, v1) * w1
        + _sample_periodic_2d(rg_t, u2, v2) * w2
    )
    return (
        np.clip(rgb, 0.0, 1.0).astype(np.float32),
        np.clip(ht, -1.0, 1.0).astype(np.float32),
        np.clip(rg, 0.03, 0.98).astype(np.float32),
    )
