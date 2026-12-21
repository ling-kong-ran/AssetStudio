"""Blueprint Vision & Dual-Layer Structural Diff Engine for AssetStudio MCP.

Uses PIL, NumPy and the daemon’s existing SciPy image processing primitives:
  1. analyze_4view_blueprint():
       - Isolates clean foreground islands for each quadrant (iso, top, front, side)
         without shadow or border contamination.
       - Extracts dense normalized orthographic contour curves:
           * top:  half_width_curve(u), wingspan_over_len, color regions measured from the input
           * side: z_top_curve(u) (captures subtle bulwark notches!), z_bot_curve(u) (captures stern undercuts!), height_over_len
           * front: width_over_height, lower_wing_dihedral_deg
       - Extracts dominant interior structural edges (panel seams, vents, tiered collars) via Sobel.
  2. compute_dual_layer_diff():
       - Tight-crops & 1:1 aligns each rendered view against its blueprint quadrant.
       - Computes Layer A: Outer Silhouette Diff (RED=missing, CYAN=excess, IoU%).
       - Computes Layer B: Interior Structural Edge Diff (YELLOW=missing internal panel seams,
         vents, tiered collars & surface creases inside the eroded silhouette).
       - Produces an uncompressed 3-column comparison PNG + compact actionable JSON diagnostics.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _largest_island_mask(mask: np.ndarray, min_area_frac: float = 0.008) -> np.ndarray:
    """Keep primary object island(s) connected to or near the dominant mass, stripping borders/text/shadows."""
    h, w = mask.shape
    # Strip 3px border margin to avoid frame lines
    clean = mask.copy()
    clean[:3, :] = False
    clean[-3:, :] = False
    clean[:, :3] = False
    clean[:, -3:] = False

    # Use the same 4-connected sample grid and thresholds throughout. A native
    # label pass avoids millions of Python visits during multi-view review.
    from scipy import ndimage as ndi

    small = clean[::2, ::2]
    sh, sw = small.shape
    labels, count = ndi.label(small)
    if not count:
        return clean
    areas = np.bincount(labels.ravel())
    main_area = int(areas[1:].max())
    threshold = min(max(12, int(main_area * 0.18)), int(sh * sw * min_area_frac * 2))
    keep = areas >= threshold
    keep[0] = False
    # Discard secondary caption strips wholly within the upper/lower margin.
    for idx, bounds in enumerate(ndi.find_objects(labels), 1):
        if keep[idx] and areas[idx] != main_area and bounds is not None:
            rows = bounds[0]
            if rows.stop <= int(sh * 0.12) or rows.start > int(sh * 0.88):
                keep[idx] = False
    keep_small = keep[labels]

    # Upsample keep_small back to full resolution and intersect with clean
    keep_full = np.repeat(np.repeat(keep_small, 2, axis=0), 2, axis=1)[:h, :w]
    out = clean & keep_full
    return out if out.any() else clean


def _open_rgb(path: str | Path) -> Image.Image:
    """Open an image file and immediately close the underlying OS file handle (prevents WinError 32 locks)."""
    with Image.open(path) as im:
        return im.convert("RGB")


def _exterior_flood_fill(bg_cand: np.ndarray) -> np.ndarray:
    """4-connected exterior flood fill from the 4 image borders on boolean candidate mask."""
    from scipy import ndimage as ndi

    if not bg_cand.size:
        return np.zeros_like(bg_cand, dtype=bool)
    return ~ndi.binary_fill_holes(~np.asarray(bg_cand, dtype=bool))


def _connected_components_2d(mask: np.ndarray, min_pixels: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Lightweight 4-connected 2D component extractor returning [(ys, xs), ...] sorted by descending area."""
    from scipy import ndimage as ndi

    if not mask.size:
        return []
    labels, count = ndi.label(mask)
    if not count:
        return []
    areas = np.bincount(labels.ravel())
    comps = []
    for idx, bounds in enumerate(ndi.find_objects(labels), 1):
        if areas[idx] < min_pixels or bounds is None:
            continue
        ys, xs = np.where(labels[bounds] == idx)
        comps.append(((ys + bounds[0].start).astype(np.int32), (xs + bounds[1].start).astype(np.int32)))
    comps.sort(key=lambda pair: len(pair[0]), reverse=True)
    return comps


def _soft_shadow_exterior(arr: np.ndarray, bg: np.ndarray, lum: np.ndarray,
                          bg_lum: float, dist_bg: np.ndarray) -> np.ndarray | None:
    """Trace diffuse darkening from the exterior of an even grey backdrop.

    A dark or blue pixel by itself is never evidence of a cast shadow. Require
    a soft transition from a uniform border, with no high-contrast contour in
    *any* channel along the way. Use an absolute edge limit so a distant
    highlight cannot affect which edges protect the foreground.
    """
    if bg_lum < 64 or np.ptp(bg) > 12 or min(lum.shape) < 64:
        return None
    border = np.concatenate((dist_bg[0], dist_bg[-1], dist_bg[:, 0], dist_bg[:, -1]))
    # Diffuse shading may reach one edge. Require consistent background on the others.
    sides = (dist_bg[0], dist_bg[-1], dist_bg[:, 0], dist_bg[:, -1])
    if np.mean(border <= 6) < 0.92 and sum(np.mean(side <= 6) >= 0.92 for side in sides) < 3:
        return None
    # Keep texture, saturated pigments and occlusion blacks out of the flood.
    tint = np.ptp(arr - bg.astype(np.float32), axis=2)
    fade = bg_lum - lum
    possible = (fade >= 0) & (fade < bg_lum * 0.67) & (tint <= np.minimum(39, 9 + 0.54 * fade))
    if not np.any(possible & (dist_bg > 30)):
        return None
    from scipy import ndimage as ndi

    # Test a full 3x3 patch even at the transition to the unshadowed ground.
    # The path must start on the background side of the transition.
    limit = float(np.clip(12000 / max(lum.shape), 14, 24))
    for channel in np.moveaxis(arr, -1, 0):
        contrast = ndi.maximum_filter(channel, 3) - ndi.minimum_filter(channel, 3)
        possible &= contrast <= limit
    return _exterior_flood_fill((dist_bg <= 6) | possible)


def _foreground_mask(im: Image.Image, is_ref: bool = True) -> np.ndarray:
    """Compute clean foreground silhouette mask robust to studio white or grey backgrounds."""
    arr = np.array(im.convert("RGB"), dtype=np.int16)
    h, w, _ = arr.shape
    if h < 2 or w < 2:
        return np.zeros((h, w), dtype=bool)
    # Sample 4 safe inset corners to estimate studio background color
    oy = min(4, h - 1)
    ox = min(4, w - 1)
    corners = np.array([arr[oy, ox], arr[oy, w - 1 - ox], arr[h - 1 - oy, ox], arr[h - 1 - oy, w - 1 - ox]])
    bg = np.median(corners, axis=0)
    dist_bg = np.abs(arr - bg).max(axis=2)
    if is_ref:
        sat = arr.max(axis=2) - arr.min(axis=2)
        lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
        bg_lum = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
        raw = (dist_bg > 30) | ((sat > 16) & (dist_bg > 16))
        soft_ext = _soft_shadow_exterior(arr, bg, lum, bg_lum, dist_bg)
        if soft_ext is not None:
            raw &= ~soft_ext
        ext_bg = _exterior_flood_fill(~raw)
        raw = raw | ((~raw) & (~ext_bg) & (dist_bg > 6))
        # A short grey gradient inside a painted face can pass through the
        # background colour without being a hole. On a uniform background
        # require actual background samples or a flat core. Preserve narrow
        # perforations, exact cutouts and uncertain noisy backgrounds.
        border=np.concatenate((dist_bg[0],dist_bg[-1],dist_bg[:,0],dist_bg[:,-1]))
        interior=~raw & ~ext_bg
        if interior.any() and np.quantile(border,.92)<=1:
            from scipy import ndimage as ndi
            groups,count=ndi.label(interior)
            flat=ndi.minimum_filter(interior,size=3)
            evidence=(dist_bg==0) | (flat & (dist_bg<=2))
            keep=np.bincount(groups[evidence],minlength=count+1)>0
            keep|=np.bincount(groups.ravel(),minlength=count+1)>=max(24,round(raw.size*.00008))
            raw|=interior & ~keep[groups]
    else:
        raw = dist_bg > 14
        ext_bg = _exterior_flood_fill(~raw)
        enclosed_holes = (~raw) & (~ext_bg)
        # Fill enclosed bright specular reflections (non-exact-bg); keep true hollow cutouts (exact flat studio bg) open!
        raw = raw | (enclosed_holes & (dist_bg > 3))
    return _largest_island_mask(raw)


def _sobel_xy(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast pure-NumPy 3x3 Sobel (gx, gy, normalized magnitude) so we check BOTH edge presence AND edge angle!"""
    g = gray.astype(np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        z = np.zeros_like(g)
        return z, z, z
    gx_c = (
        -g[:-2, :-2] + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2] + 2.0 * g[1:-1, 2:]
        - g[2:, :-2] + g[2:, 2:]
    )
    gy_c = (
        -g[:-2, :-2] - 2.0 * g[:-2, 1:-1] - g[:-2, 2:]
        + g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:]
    )
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[1:-1, 1:-1] = gx_c
    gy[1:-1, 1:-1] = gy_c
    mag = np.sqrt(gx * gx + gy * gy)
    p99 = float(np.percentile(mag, 99.2)) if mag.size else 1.0
    if p99 > 1e-3:
        mag = np.clip(mag / p99, 0.0, 1.0)
    return gx, gy, mag


def _sobel_edges(gray: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 Sobel gradient magnitude normalized to [0, 1]."""
    return _sobel_xy(gray)[2]


def _detect_curve_breakpoints(curve: list[list[float]], name: str) -> list[dict[str, Any]]:
    """Detect sharp step corners, flat notches, and concave C-arch inflections on 1D orthographic curves."""
    if len(curve) < 5:
        return []
    us = np.array([p[0] for p in curve], dtype=np.float32)
    zs = np.array([p[1] for p in curve], dtype=np.float32)
    du = np.maximum(1e-4, np.diff(us))
    dz = np.diff(zs) / du
    d2 = np.diff(dz)
    pts: list[dict[str, Any]] = []
    for i in range(len(d2)):
        curv = float(d2[i])
        if abs(curv) > 0.65:
            kind = "concave_arch_or_step_up" if curv > 0 else "convex_crest_or_drop"
            pts.append({
                "curve": name,
                "u": round(float(us[i + 1]), 3),
                "zOverLen": round(float(zs[i + 1]), 4),
                "kind": kind,
                "strength": round(abs(curv), 2),
            })
    pts.sort(key=lambda x: x["strength"], reverse=True)
    return pts[:6]


def _erode_mask(mask: np.ndarray, radius: int = 4) -> np.ndarray:
    """Fast binary erosion using separable sliding-window sum."""
    if radius <= 0:
        return mask
    m = mask.astype(np.uint8)
    k = 2 * radius + 1
    # Horizontal exact sliding sum via cumsum with leading zero column
    ph = np.pad(m, ((0, 0), (radius, radius)), mode="constant", constant_values=0)
    z0 = np.zeros((m.shape[0], 1), dtype=np.int32)
    cs = np.concatenate([z0, np.cumsum(ph, axis=1, dtype=np.int32)], axis=1)
    h_sum = cs[:, k:] - cs[:, :-k]
    hm = (h_sum == k).astype(np.uint8)
    # Vertical
    pv = np.pad(hm, ((radius, radius), (0, 0)), mode="constant", constant_values=0)
    z1 = np.zeros((1, m.shape[1]), dtype=np.int32)
    csv = np.concatenate([z1, np.cumsum(pv, axis=0, dtype=np.int32)], axis=0)
    v_sum = csv[k:, :] - csv[:-k, :]
    return v_sum == k


def _dilate_mask(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fast binary dilation using separable sliding-window sum."""
    if radius <= 0:
        return mask
    return ~_erode_mask(~mask, radius=radius)


def _gutter_split(counts: np.ndarray, lo: int, hi: int, center: int) -> int:
    """Split index for a 2-panel band: the exact centre when it crosses no artwork, otherwise the
    middle of the emptiest run of lines inside [lo, hi) (the gutter between the two panels)."""
    if counts[center] == 0 or hi - lo < 3:
        return center
    seg = counts[lo:hi]
    floor = int(seg.min())
    if floor >= counts[center]:
        return center
    ok = seg <= floor
    best, run_start, best_len = center, None, 0
    for i, flag in enumerate(np.append(ok, False)):
        if flag and run_start is None:
            run_start = i
        elif not flag and run_start is not None:
            run_len = i - run_start
            mid = lo + run_start + run_len // 2
            if run_len > best_len or (run_len == best_len and abs(mid - center) < abs(best - center)):
                best, best_len = mid, run_len
            run_start = None
    return int(best)


def _sheet_split_lines(ref_im: Image.Image) -> tuple[int, int, int]:
    """(row split, column split of the top band, column split of the bottom band) for a 2x2 sheet.
    AI sheets often let a part (a fan, a cast shadow) cross the exact centre line; cutting there
    drops a fragment of one view into its neighbour and corrupts both silhouettes."""
    w, h = ref_im.size
    if w < 8 or h < 8:
        return h // 2, w // 2, w // 2
    step = max(1, min(w, h) // 400)
    arr = np.asarray(ref_im.convert("RGB"), dtype=np.int16)[::step, ::step]
    sh, sw, _ = arr.shape
    o = 2
    corners = np.array([arr[o, o], arr[o, sw - 1 - o], arr[sh - 1 - o, o], arr[sh - 1 - o, sw - 1 - o]])
    bg = np.median(corners, axis=0)
    fg = np.abs(arr - bg).max(axis=2) > 24

    def _band(counts: np.ndarray, n: int) -> int:
        return _gutter_split(counts, int(n * 0.3), int(n * 0.7), n // 2)

    rs = _band(fg.sum(axis=1), sh)
    ct = _band(fg[:rs].sum(axis=0), sw) if rs > 0 else sw // 2
    cb = _band(fg[rs:].sum(axis=0), sw) if rs < sh else sw // 2
    return (min(h - 1, rs * step) if rs != sh // 2 else h // 2,
            min(w - 1, ct * step) if ct != sw // 2 else w // 2,
            min(w - 1, cb * step) if cb != sw // 2 else w // 2)


def _split_4view_quadrants(
    ref_im: Image.Image,
    quadrants: dict[str, list[int]] | None = None,
) -> dict[str, Image.Image]:
    """Split a standard 2x2 4-view blueprint sheet into iso (TL), top (TR), front (BL), side (BR).
    Without explicit `quadrants` the cut follows the blank gutters between panels (see _sheet_split_lines)."""
    w, h = ref_im.size
    need_auto = not (quadrants and all(k in quadrants and len(quadrants[k]) == 4 for k in ("iso", "top", "front", "side")))
    hh, hw_top, hw_bot = _sheet_split_lines(ref_im) if need_auto else (h // 2, w // 2, w // 2)
    default_boxes = {
        "iso": (0, 0, hw_top, hh),
        "top": (hw_top, 0, w, hh),
        "front": (0, hh, hw_bot, h),
        "side": (hw_bot, hh, w, h),
    }
    out: dict[str, Image.Image] = {}
    for key, dbox in default_boxes.items():
        if quadrants and key in quadrants and len(quadrants[key]) == 4:
            x0, y0, x1, y1 = [int(v) for v in quadrants[key]]
            cx0, cy0 = max(0, min(w - 1, x0)), max(0, min(h - 1, y0))
            cx1, cy1 = max(cx0 + 1, min(w, x1)), max(cy0 + 1, min(h, y1))
            out[key] = ref_im.crop((cx0, cy0, cx1, cy1))
        else:
            out[key] = ref_im.crop(dbox)
    return out


def _tight_crop_fit(
    im: Image.Image,
    size: int = 512,
    is_ref: bool = False,
    pad: int = 24,
) -> tuple[Image.Image, np.ndarray, tuple[int, int, int, int]]:
    """Tight-crop foreground island and fit centered inside a size x size canvas."""
    rgb = im.convert("RGB")
    mask = _foreground_mask(rgb, is_ref=is_ref)
    ys, xs = np.where(mask)
    if len(xs) < 16:
        arr = np.array(rgb.resize((size, size), Image.LANCZOS))
        return Image.fromarray(arr), np.zeros((size, size), dtype=bool), (0, 0, rgb.width, rgb.height)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    sub = rgb.crop((x0, y0, x1 + 1, y1 + 1))
    m_sub = Image.fromarray((mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255))
    sw, sh = sub.size
    sc = (size - 2 * pad) / max(1, max(sw, sh))
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    sub_r = sub.resize((nw, nh), Image.LANCZOS)
    m_r = m_sub.resize((nw, nh), Image.NEAREST)
    arr0 = np.array(rgb)
    cy_c, cx_c = min(4, arr0.shape[0] - 1), min(4, arr0.shape[1] - 1)
    bg_col = (245, 246, 250) if is_ref else tuple(int(c) for c in arr0[cy_c, cx_c])
    canvas = Image.new("RGB", (size, size), bg_col)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(sub_r, (ox, oy))
    m_can = Image.new("L", (size, size), 0)
    m_can.paste(m_r, (ox, oy))
    return canvas, (np.array(m_can) > 128), (x0, y0, x1, y1)


def _rgb_to_hex(rgb: tuple[int, int, int] | np.ndarray) -> str:
    r, g, b = [max(0, min(255, int(round(float(c))))) for c in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def _rgb_to_hsv_np(rgb_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized RGB [0..255] -> (hue_deg [0..360), sat [0..1], val [0..1])."""
    f = rgb_arr.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    sat = np.where(mx > 1e-5, df / np.maximum(mx, 1e-5), 0.0)
    h = np.zeros_like(mx)
    nz = df > 1e-5
    r_m = nz & (mx == r)
    g_m = nz & (~r_m) & (mx == g)
    b_m = nz & (~r_m) & (~g_m)
    h[r_m] = (60.0 * ((g[r_m] - b[r_m]) / df[r_m])) % 360.0
    h[g_m] = (60.0 * ((b[g_m] - r[g_m]) / df[g_m]) + 120.0) % 360.0
    h[b_m] = (60.0 * ((r[b_m] - g[b_m]) / df[b_m]) + 240.0) % 360.0
    return h, sat, mx


def _hue_family_name(hue_deg: float) -> str:
    """Map any hue angle [0..360) to a clean asset-agnostic color-family label."""
    h = float(hue_deg) % 360.0
    if h < 18.0 or h >= 342.0:
        return "red"
    if h < 45.0:
        return "amber"
    if h < 72.0:
        return "yellow"
    if h < 155.0:
        return "green"
    if h < 198.0:
        return "cyan"
    if h < 252.0:
        return "blue"
    if h < 298.0:
        return "violet"
    return "magenta"


def _circular_hue_dist_deg(h1: np.ndarray, h2: float) -> np.ndarray:
    d = np.abs(h1 - float(h2)) % 360.0
    return np.minimum(d, 360.0 - d)


def _discover_chromatic_prototypes(
    rgb_arr: np.ndarray,
    fg_mask: np.ndarray,
    *,
    max_accents: int = 3,
    min_cov_frac: float = 0.012,
) -> list[dict[str, Any]]:
    """Asset-agnostic automatic hue-cluster discovery directly from foreground pixels.

    Discovers up to `max_accents` distinct saturated chromatic zones (red, amber, yellow,
    green, cyan, blue, violet, magenta — ANY color on ANY 3D asset!) via deterministic
    circular hue-histogram peak finding. Zero hardcoded color assumptions.
    """
    fg_cnt = int(fg_mask.sum())
    if fg_cnt < 32:
        return []
    h, sat, val = _rgb_to_hsv_np(rgb_arr)
    chroma_m = fg_mask & (sat >= 0.20) & (val >= 0.20)
    c_hues = h[chroma_m]
    if c_hues.size < max(16, int(fg_cnt * min_cov_frac)):
        return []

    # 36-bin (10 deg/bin) circular hue histogram with gentle 3-tap circular smoothing
    bins = 36
    hist, _ = np.histogram(c_hues, bins=bins, range=(0.0, 360.0))
    hf = hist.astype(np.float32)
    smooth = 0.25 * np.roll(hf, -1) + 0.50 * hf + 0.25 * np.roll(hf, 1)

    protos: list[dict[str, Any]] = []
    used_names: dict[str, int] = {}
    min_px = max(16, int(fg_cnt * min_cov_frac))
    work = smooth.copy()
    for _ in range(max_accents):
        bi = int(np.argmax(work))
        if work[bi] < min_px * 0.28:
            break
        center_deg = (bi + 0.5) * (360.0 / bins)
        # Refine exact circular mean hue within +/- 28 deg of peak
        near = _circular_hue_dist_deg(c_hues, center_deg) <= 28.0
        if int(near.sum()) < min_px:
            # Suppress this bin and continue
            for off in range(-3, 4):
                work[(bi + off) % bins] = 0.0
            continue
        ang = np.radians(c_hues[near])
        mean_deg = float(math.degrees(math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean())))) % 360.0
        fam = _hue_family_name(mean_deg)
        idx_u = used_names.get(fam, 0)
        used_names[fam] = idx_u + 1
        pname = f"chroma_{fam}" if idx_u == 0 else f"chroma_{fam}_{idx_u + 1}"
        protos.append({
            "name": pname,
            "hueCenterDeg": round(mean_deg, 1),
            "hueHalfWidthDeg": 30.0,
            "satMin": 0.18,
            "valMin": 0.18,
            "coveragePct": round(100.0 * float(near.sum()) / fg_cnt, 2),
        })
        # Suppress +/- 45 deg around discovered peak so next cluster is genuinely distinct
        for off in range(-4, 5):
            work[(bi + off) % bins] = 0.0
    return protos


def _segment_universal_zones(
    rgb_arr: np.ndarray,
    fg_mask: np.ndarray,
    prototypes: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Segment any 3D asset foreground into universal chromatic clusters + darkNeutral + neutralBase."""
    protos = list(prototypes) if prototypes is not None else _discover_chromatic_prototypes(rgb_arr, fg_mask)
    h, sat, val = _rgb_to_hsv_np(rgb_arr)
    r = rgb_arr[:, :, 0].astype(np.float32)
    g = rgb_arr[:, :, 1].astype(np.float32)
    b = rgb_arr[:, :, 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    zones: dict[str, np.ndarray] = {}
    claimed = np.zeros_like(fg_mask, dtype=bool)
    if protos:
        # Assign each chromatic pixel strictly to its nearest matching prototype (zero overlap!)
        dists = np.stack([_circular_hue_dist_deg(h, float(pr["hueCenterDeg"])) for pr in protos], axis=0)
        best_i = np.argmin(dists, axis=0)
        best_d = np.min(dists, axis=0)
        for pi, pr in enumerate(protos):
            m_p = (
                fg_mask
                & (best_i == pi)
                & (best_d <= float(pr.get("hueHalfWidthDeg", 30.0)))
                & (sat >= float(pr.get("satMin", 0.18)))
                & (val >= float(pr.get("valMin", 0.18)))
            )
            zones[str(pr["name"])] = m_p
            claimed |= m_p

    dark_m = fg_mask & (~claimed) & (sat < 0.28) & (lum < 88.0)
    zones["darkNeutral"] = dark_m
    zones["neutralBase"] = fg_mask & (~claimed) & (~dark_m)
    return zones, protos


def _extract_material_palette(rgb_arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Sample exact sRGB hex tones directly from blueprint pixels using universal chromatic clustering."""
    if int(mask.sum()) < 30:
        return {}
    pts_all = rgb_arr[mask].astype(np.float32)
    fg_total = max(1, len(pts_all))
    zones, protos = _segment_universal_zones(rgb_arr, mask)

    def _stats(sel_mask: np.ndarray) -> dict[str, Any] | None:
        sub = rgb_arr[sel_mask].astype(np.float32)
        if len(sub) < 16:
            return None
        slum = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
        order = np.argsort(slum)
        s_sorted = sub[order]
        n = len(s_sorted)
        dark_rgb = np.median(s_sorted[max(0, int(n * 0.08)) : max(1, int(n * 0.28))], axis=0)
        mid_rgb = np.median(s_sorted[int(n * 0.38) : max(int(n * 0.38) + 1, int(n * 0.68))], axis=0)
        hi_rgb = np.median(s_sorted[int(n * 0.78) : max(int(n * 0.78) + 1, int(n * 0.96))], axis=0)
        return {
            "coveragePct": round(100.0 * len(sub) / fg_total, 2),
            "darkHex": _rgb_to_hex(dark_rgb),
            "midHex": _rgb_to_hex(mid_rgb),
            "highlightHex": _rgb_to_hex(hi_rgb),
            "midRGB": [int(round(x)) for x in mid_rgb],
        }

    palette: dict[str, Any] = {}
    for cname in ("neutralBase", "darkNeutral"):
        st = _stats(zones[cname])
        if st:
            palette[cname] = st
    for pr in protos:
        pname = str(pr["name"])
        st = _stats(zones[pname])
        if st:
            st["hueCenterDeg"] = pr["hueCenterDeg"]
            palette[pname] = st
    return palette


def analyze_4view_blueprint(
    ref_image_path: str,
    *,
    quadrants: dict[str, list[int]] | None = None,
    samples: int = 33,
    out_debug_path: str | None = None,
    asset_len: float | None = None,
    ship_len: float | None = None,
    y_origin: float | None = None,
    y_prow: float | None = None,
    z_origin: float = 0.0,
) -> dict[str, Any]:
    """Extract dense normalized orthographic silhouette curves, interior edge clusters & universal pigment palette."""
    resolved_len = float(asset_len if asset_len is not None else (ship_len if ship_len is not None else 1.0))
    resolved_y0 = float(y_origin if y_origin is not None else (y_prow if y_prow is not None else -0.5 * resolved_len))
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)
    n_s = max(9, min(65, int(samples)))

    result: dict[str, Any] = {
        "refImagePath": str(ref_p),
        "sheetSize": [ref_im.width, ref_im.height],
        "views": {},
        "materialPalette": {},
        "modelingHints": [],
    }

    debug_tiles: dict[str, Image.Image] = {}
    palette_rgb_chunks: list[np.ndarray] = []
    palette_mask_chunks: list[np.ndarray] = []

    for key in ("top", "side", "front", "iso"):
        qim = quads[key]
        mask = _foreground_mask(qim, is_ref=True)
        ys, xs = np.where(mask)
        if len(xs) < 20:
            result["views"][key] = {"detected": False}
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)
        sub_rgb = np.array(qim.crop((x0, y0, x1 + 1, y1 + 1)), dtype=np.uint8)
        sub_m = mask[y0 : y1 + 1, x0 : x1 + 1]
        palette_rgb_chunks.append(sub_rgb[sub_m])
        palette_mask_chunks.append(np.ones((int(sub_m.sum()),), dtype=bool))
        sub_gray = (0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2])

        # Interior Sobel edges (excluding 4px outer contour)
        edges = _sobel_edges(sub_gray)
        inner_m = _erode_mask(sub_m, radius=4)
        inner_edges = (edges > 0.24) & inner_m

        vinfo: dict[str, Any] = {
            "detected": True,
            "bbox": [x0, y0, x1, y1],
            "sizePx": [bw, bh],
            "aspect": round(bw / bh, 4),
            "interiorEdgeDensity": round(float(inner_edges.sum()) / max(1.0, float(inner_m.sum())), 4),
        }

        if key == "top":
            # Sample half-width profile along X (left=0=bow, right=1=stern)
            hw_curve = []
            for i in range(n_s):
                u = i / (n_s - 1)
                xx = int(round(u * (bw - 1)))
                col = np.where(sub_m[:, xx])[0]
                hw = round(float(col.max() - col.min()) / (2.0 * bw), 4) if len(col) > 1 else 0.0
                hw_curve.append([round(u, 3), hw])
            vinfo["wingspanOverLen"] = round(bh / bw, 4)
            vinfo["totalHalfWidthCurve"] = hw_curve

            # Universal automatic chromatic region segmentation on TOP view (any color palette!)
            top_zones, top_protos = _segment_universal_zones(sub_rgb, sub_m)
            regions: dict[str, Any] = {}
            for pr in top_protos:
                rname = str(pr["name"])
                rm = top_zones[rname]
                rys, rxs = np.where(rm)
                if len(rxs) > 30:
                    rx0, rx1, ry0, ry1 = int(rxs.min()), int(rxs.max()), int(rys.min()), int(rys.max())
                    rcurve = []
                    for i in range(13):
                        u_loc = i / 12.0
                        xx = int(round(rx0 + u_loc * (rx1 - rx0)))
                        col = np.where(rm[:, xx])[0]
                        rhw = round(float(col.max() - col.min()) / (2.0 * bw), 4) if len(col) > 1 else 0.0
                        rcurve.append([round(xx / max(1, bw - 1), 3), rhw])
                    regions[rname] = {
                        "hueCenterDeg": pr["hueCenterDeg"],
                        "xRangeFrac": [round(rx0 / bw, 3), round(rx1 / bw, 3)],
                        "maxHalfWidthOverLen": round((ry1 - ry0) / (2.0 * bw), 4),
                        "halfWidthCurve": rcurve,
                    }
            vinfo["colorRegions"] = regions
            for rname, rinfo in regions.items():
                front_margin = float(rinfo["xRangeFrac"][0])
                if front_margin > 0.05 and float(rinfo["maxHalfWidthOverLen"]) > 0.08:
                    result["modelingHints"].append(
                        f"TOP: chromatic zone '{rname}' starts at u={front_margin:.3f} -> preserve {front_margin*100:.1f}% front body margin before this inset!"
                    )

        elif key == "side":
            z_top_curve = []
            z_bot_curve = []
            for i in range(n_s):
                u = i / (n_s - 1)
                xx = int(round(u * (bw - 1)))
                col = np.where(sub_m[:, xx])[0]
                if len(col) > 1:
                    # Normalize Z relative to asset length bw (0 = lowest foreground pixel)
                    zt = round(float(bh - 1 - col.min()) / bw, 4)
                    zb = round(float(bh - 1 - col.max()) / bw, 4)
                else:
                    zt, zb = 0.0, 0.0
                z_top_curve.append([round(u, 3), zt])
                z_bot_curve.append([round(u, 3), zb])
            vinfo["heightOverLen"] = round(bh / bw, 4)
            vinfo["zTopCurve"] = z_top_curve
            vinfo["zBotCurve"] = z_bot_curve
            vinfo["sharpFeatureBreakpoints"] = (
                _detect_curve_breakpoints(z_top_curve, "zTop")
                + _detect_curve_breakpoints(z_bot_curve, "zBot")
            )

            # Detect major vertical interior structural zones (seams, vents, tiered stern collars)
            col_edge_density = inner_edges.mean(axis=0)
            hot_cols = []
            step = max(1, bw // 16)
            for bi in range(16):
                c0, c1 = bi * step, min(bw, (bi + 1) * step)
                val = float(col_edge_density[c0:c1].mean())
                if val > 0.06:
                    hot_cols.append([round((c0 + c1) / (2.0 * bw), 2), round(val, 3)])
            vinfo["interiorDetailHotspotsU"] = hot_cols
            side_rulers = _extract_side_internal_rulers(sub_rgb.astype(np.float32), sub_m)
            vinfo["internalRulers"] = side_rulers
            for rl in side_rulers:
                if rl.get("upperToLowerRatio") is not None:
                    result["modelingHints"].append(
                        f"SIDE RULER [{rl['id']}]: zoneZ=[{rl['zoneBotZOverLen']:.3f}L, {rl['zoneTopZOverLen']:.3f}L], "
                        f"BLUE:GREEN vertical ratio={rl['upperToLowerRatio']:.2f}, "
                        f"BLUE leading slant={rl['leadingEdgeSlantDeg']:+.1f}deg, "
                        f"GREEN lower-seam slant={rl['lowerSeamSlantDeg']}deg"
                    )

        elif key == "front":
            vinfo["widthOverHeight"] = round(bw / bh, 4)
            # Sample half-width from bottom (v=0) to top (v=1)
            fw_curve = []
            for i in range(13):
                vv = i / 12.0
                yy = int(round((1.0 - vv) * (bh - 1)))
                row = np.where(sub_m[yy, :])[0]
                hw = round(float(row.max() - row.min()) / (2.0 * bh), 4) if len(row) > 1 else 0.0
                fw_curve.append([round(vv, 3), hw])
            vinfo["halfWidthByHeightCurve"] = fw_curve

        result["views"][key] = vinfo

        if out_debug_path:
            dbg = Image.fromarray(sub_rgb.copy())
            d_arr = np.array(dbg)
            # Highlight interior detected panel/seam edges in bright magenta
            d_arr[inner_edges] = (255, 60, 210)
            dbg = Image.fromarray(d_arr)
            draw = ImageDraw.Draw(dbg)
            # Draw outer contour dots in cyan
            if key == "side":
                for u, zt in vinfo["zTopCurve"]:
                    px = int(round(u * (bw - 1)))
                    py = int(round(bh - 1 - zt * bw))
                    draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(0, 240, 255))
                for u, zb in vinfo["zBotCurve"]:
                    px = int(round(u * (bw - 1)))
                    py = int(round(bh - 1 - zb * bw))
                    draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(80, 255, 110))
            elif key == "top":
                cy = bh // 2
                for u, hw in vinfo["totalHalfWidthCurve"]:
                    px = int(round(u * (bw - 1)))
                    dy = int(round(hw * bw))
                    draw.ellipse((px - 2, cy - dy - 2, px + 2, cy - dy + 2), fill=(0, 240, 255))
                    draw.ellipse((px - 2, cy + dy - 2, px + 2, cy + dy + 2), fill=(0, 240, 255))
            debug_tiles[key] = dbg

    if palette_rgb_chunks:
        all_pts = np.concatenate(palette_rgb_chunks, axis=0).reshape(-1, 1, 3)
        all_m = np.ones((all_pts.shape[0], 1), dtype=bool)
        result["materialPalette"] = _extract_material_palette(all_pts, all_m)

    if out_debug_path and debug_tiles:
        dp = Path(out_debug_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        sz = 460
        sheet = Image.new("RGB", (sz * 2, sz * 2), (24, 26, 34))
        pos = {"iso": (0, 0), "top": (sz, 0), "front": (0, sz), "side": (sz, sz)}
        for k, tile in debug_tiles.items():
            sc = (sz - 36) / max(1, max(tile.width, tile.height))
            nw, nh = max(1, int(tile.width * sc)), max(1, int(tile.height * sc))
            tr = tile.resize((nw, nh), Image.LANCZOS)
            ox, oy = pos[k][0] + (sz - nw) // 2, pos[k][1] + (sz - nh) // 2
            sheet.paste(tr, (ox, oy))
            ImageDraw.Draw(sheet).text((pos[k][0] + 10, pos[k][1] + 8), f"{k.upper()} contours + interior seams (magenta)", fill=(255, 255, 160))
        sheet.save(dp, compress_level=1)
        result["debugOverlayPath"] = str(dp)

    # Step 1 Product Upgrade: Always bundle zero-LLM camera pitch estimates & millimeter semantic anchors!
    try:
        result["cameraAngles"] = estimate_reference_camera_angles(str(ref_p), quadrants=quadrants)
    except Exception:
        pass
    try:
        result["semanticAnchors"] = extract_semantic_anchors(
            str(ref_p),
            asset_len=resolved_len,
            y_origin=resolved_y0,
            z_origin=z_origin,
            quadrants=quadrants,
        )
    except Exception:
        pass

    # Cross-view orthographic consistency check (TOP W/L vs SIDE H/L vs FRONT W/H)
    try:
        tv = result["views"].get("top") or {}
        sv = result["views"].get("side") or {}
        fv = result["views"].get("front") or {}
        tw_l = float(tv.get("wingspanOverLen") or 0.0)
        sh_l = float(sv.get("heightOverLen") or 0.0)
        fw_h = float(fv.get("widthOverHeight") or 0.0)
        if tw_l > 0.05 and sh_l > 0.05 and fw_h > 0.05:
            implied_fw_h = tw_l / sh_l
            mismatch_pct = abs(implied_fw_h - fw_h) / max(0.05, fw_h) * 100.0
            consistent = mismatch_pct <= 8.0
            result["orthographicConsistency"] = {
                "topWidthOverLength": round(tw_l, 4),
                "sideHeightOverLength": round(sh_l, 4),
                "impliedFrontWidthOverHeight": round(implied_fw_h, 4),
                "actualFrontWidthOverHeight": round(fw_h, 4),
                "aspectMismatchPct": round(mismatch_pct, 2),
                "consistent": consistent,
            }
            if not consistent:
                result["modelingHints"].append(
                    f"ORTHOGRAPHIC ASPECT MISMATCH ({mismatch_pct:.1f}%): TOP W/L ({tw_l:.3f}) / SIDE H/L ({sh_l:.3f}) implies FRONT W/H={implied_fw_h:.3f}, "
                    f"but FRONT view shows W/H={fw_h:.3f}. Compare projected widths and protrusions in TOP and FRONT before changing the overall scale."
                )
    except Exception:
        pass

    return result


def _material_zone_masks(
    rgb_arr: np.ndarray,
    fg_mask: np.ndarray,
    prototypes: list[dict[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Asset-agnostic semantic material zone masks (auto-discovered chromatic clusters + darkNeutral + neutralBase)."""
    zones, _ = _segment_universal_zones(rgb_arr, fg_mask, prototypes=prototypes)
    return zones


def _extract_side_internal_rulers(
    rgb_arr: np.ndarray,
    fg_mask: np.ndarray,
    gx: np.ndarray | None = None,
    gy: np.ndarray | None = None,
    mag: np.ndarray | None = None,
    prototypes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Asset-agnostic semantic boundary & vertical cross-section rulers ('auto blue/green lines').

    Automatically discovers dominant chromatic semantic clusters from the asset (red/amber/green/cyan/blue/violet/etc.,
    falling back to darkNeutral on monochrome assets!) and measures:
      - Along-edge leading boundary (BLUE): vertical height/L, slant deg from vertical
      - Vertical cross-section ratio (BLUE vs GREEN): upper height vs lower height & upperToLowerRatio
      - Dominant lower-zone interior seam slant angle (GREEN)
    """
    ys_f, xs_f = np.where(fg_mask)
    if len(xs_f) < 64:
        return []
    x0, x1 = int(xs_f.min()), int(xs_f.max())
    y0, y1 = int(ys_f.min()), int(ys_f.max())
    L = max(1, x1 - x0)
    fg_area = int(fg_mask.sum())

    if gx is None or gy is None or mag is None:
        gray = 0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
        gx, gy, mag = _sobel_xy(gray.astype(np.float32))

    zones, used_protos = _segment_universal_zones(rgb_arr, fg_mask, prototypes=prototypes)
    rulers: list[dict[str, Any]] = []
    # Scale minimum pixel area proportionally to image span so size=192..256 matches tile_size=512!
    min_zone_px = max(12, int(round(45.0 * (L / 460.0) ** 2)))
    min_cols = max(3, int(round(6.0 * (L / 460.0))))

    # Track ALL discovered chromatic accent zones (up to 2 strongest); fallback to darkNeutral on monochrome assets!
    target_znames = [str(pr["name"]) for pr in used_protos[:2]]
    if not target_znames:
        target_znames = ["darkNeutral"]

    for zname in target_znames:
        zm = zones.get(zname)
        if zm is None:
            continue
        if int(zm.sum()) < max(min_zone_px, int(fg_area * 0.012)):
            continue
        # Split disjoint horizontal clusters (e.g. bow pod accent vs rear tail accent) by column presence
        col_counts = zm.sum(axis=0)
        active_cols = np.where(col_counts >= 2)[0]
        if len(active_cols) < min_cols:
            continue
        gap_thr = max(3, int(L * 0.04))
        clusters: list[tuple[int, int]] = []
        cs = int(active_cols[0])
        prev = cs
        for c in active_cols[1:]:
            ci = int(c)
            if ci - prev > gap_thr:
                clusters.append((cs, prev))
                cs = ci
            prev = ci
        clusters.append((cs, prev))

        for c0, c1 in clusters:
            sub_m = np.zeros_like(zm)
            sub_m[:, c0 : c1 + 1] = zm[:, c0 : c1 + 1]
            c_area = int(sub_m.sum())
            if c_area < max(min_zone_px, int(fg_area * 0.014)):
                continue
            cys, cxs = np.where(sub_m)
            u_min = (c0 - x0) / L
            u_max = (c1 - x0) / L
            u_center = (float(cxs.mean()) - x0) / L
            span_u = max(0.01, u_max - u_min)
            # Tag position deterministically by (horizontal, vertical) quadrant so e.g. bow pod vs winglet never collide!
            pos_tag = "front" if u_center < 0.35 else ("mid" if u_center < 0.65 else "rear")
            z_center_norm = (y1 - float(cys.mean())) / L
            v_tag = "hi" if z_center_norm > 0.17 else "lo"
            ruler_id = f"{zname}_{pos_tag}_{v_tag}"

            # 1. Sample vertical cross-section near the leading quarter of the island (where blue & green meet)
            u_probe = min(u_max - 0.01, u_min + min(0.06, span_u * 0.22))
            px_probe = max(x0, min(x1, int(round(x0 + u_probe * L))))
            # Average over a narrow ±2px window for sub-pixel stability
            z_tops, z_bots, fg_tops, fg_bots = [], [], [], []
            for dx in range(-2, 3):
                px = max(x0, min(x1, px_probe + dx))
                zc = np.where(sub_m[:, px])[0]
                fc = np.where(fg_mask[:, px])[0]
                if len(zc) >= 2 and len(fc) >= 4:
                    z_tops.append((y1 - float(zc.min())) / L)
                    z_bots.append((y1 - float(zc.max())) / L)
                    fg_tops.append((y1 - float(fc.min())) / L)
                    fg_bots.append((y1 - float(fc.max())) / L)
            if not z_tops:
                continue
            z_zone_top = float(np.median(z_tops))
            z_zone_bot = float(np.median(z_bots))
            z_fg_top = float(np.median(fg_tops))
            z_fg_bot = float(np.median(fg_bots))
            zone_h = max(0.0, z_zone_top - z_zone_bot)
            upper_h = max(0.0, z_fg_top - z_zone_bot)
            lower_h = max(0.0, z_zone_bot - z_fg_bot)
            upper_to_lower = round(upper_h / max(0.008, lower_h), 3) if lower_h > 0.015 else None

            # 2. Trace leading edge (leftmost pixel per row across the leading 35% of the cluster) -> BLUE line!
            lead_c_max = min(c1, c0 + max(8, int((c1 - c0) * 0.42)))
            lead_rows_y = []
            lead_rows_x = []
            for ry in range(int(cys.min()), int(cys.max()) + 1):
                row_xs = np.where(sub_m[ry, c0 : lead_c_max + 1])[0]
                if len(row_xs) >= 2:
                    lead_rows_y.append(ry)
                    lead_rows_x.append(c0 + int(row_xs.min()))
            if len(lead_rows_y) >= 5:
                ly = np.array(lead_rows_y, dtype=np.float32)
                lx = np.array(lead_rows_x, dtype=np.float32)
                # Fit robust linear slope dx/dy over the central 80% of rows to ignore corner rounding
                n_r = len(ly)
                sl = slice(max(0, int(n_r * 0.10)), max(2, int(n_r * 0.90)))
                ly_c, lx_c = ly[sl], lx[sl]
                if len(ly_c) >= 3 and (ly_c.max() - ly_c.min()) >= 3:
                    slope_dx_dy = float(np.polyfit(ly_c, lx_c, 1)[0])
                    # Positive angle = slants down-and-right (\), Negative = slants down-and-left (/)
                    lead_slant_deg = round(math.degrees(math.atan(slope_dx_dy)), 1)
                    x_top_fit = float(lx_c[0])
                    x_bot_fit = float(lx_c[-1])
                    y_top_fit = float(ly_c[0])
                    y_bot_fit = float(ly_c[-1])
                else:
                    lead_slant_deg = 0.0
                    x_top_fit, x_bot_fit = float(lx[0]), float(lx[-1])
                    y_top_fit, y_bot_fit = float(ly[0]), float(ly[-1])
            else:
                lead_slant_deg = 0.0
                x_top_fit = x_bot_fit = float(px_probe)
                y_top_fit = y1 - z_zone_top * L
                y_bot_fit = y1 - z_zone_bot * L

            # 3. Measure dominant near-vertical seam slant angle directly BELOW the leading zone -> GREEN line!
            lower_seam_deg = None
            y_below_top = int(round(y1 - z_zone_bot * L)) + 2
            y_below_bot = int(round(y1 - z_fg_bot * L)) - 3
            x_win0 = max(x0 + 2, int(round(x0 + (u_min - 0.07) * L)))
            x_win1 = min(x1 - 2, int(round(x0 + (u_min + 0.09) * L)))
            if y_below_bot - y_below_top >= 8 and x_win1 - x_win0 >= 8:
                sub_fg = _erode_mask(fg_mask, radius=2)[y_below_top:y_below_bot, x_win0:x_win1]
                sub_gx = gx[y_below_top:y_below_bot, x_win0:x_win1]
                sub_gy = gy[y_below_top:y_below_bot, x_win0:x_win1]
                sub_mag = mag[y_below_top:y_below_bot, x_win0:x_win1]
                # Near-vertical seams have strong horizontal gradient |gx| > 0.7 * |gy|
                seam_sel = sub_fg & (sub_mag > 0.16) & (np.abs(sub_gx) > np.abs(sub_gy) * 0.70)
                if int(seam_sel.sum()) >= 12:
                    # Edge tangent vector perpendicular to gradient (gx, gy) pointing downward (dy > 0):
                    # t = (-gy, gx) if gx >= 0 else (gy, -gx) -> dx/dy = -gy / gx
                    sgx = sub_gx[seam_sel]
                    sgy = sub_gy[seam_sel]
                    wgt = sub_mag[seam_sel]
                    # Angle from vertical: atan2(dx, dy) where dy > 0 -> atan(-sgy / sgx)
                    angles = np.degrees(np.arctan(-sgy / np.where(np.abs(sgx) > 1e-4, sgx, 1e-4)))
                    # Weighted median angle (robust to outlier horizontal grooves)
                    order = np.argsort(angles)
                    cdf = np.cumsum(wgt[order])
                    med_idx = int(np.searchsorted(cdf, 0.5 * cdf[-1]))
                    lower_seam_deg = round(float(angles[order[min(med_idx, len(order) - 1)]]), 1)

            rulers.append({
                "id": ruler_id,
                "zone": zname,
                "uRange": [round(u_min, 3), round(u_max, 3)],
                "uProbe": round(u_probe, 3),
                "zoneTopZOverLen": round(z_zone_top, 4),
                "zoneBotZOverLen": round(z_zone_bot, 4),
                "zoneHeightOverLen": round(zone_h, 4),
                "upperSpanOverLen": round(upper_h, 4),
                "lowerSpanOverLen": round(lower_h, 4),
                "upperToLowerRatio": upper_to_lower,
                "leadingEdgeSlantDeg": lead_slant_deg,
                "lowerSeamSlantDeg": lower_seam_deg,
                "blueLinePx": [round(x_top_fit, 1), round(y_top_fit, 1), round(x_bot_fit, 1), round(y_bot_fit, 1)],
                "greenLinePx": [
                    px_probe,
                    int(round(y1 - z_zone_bot * L)),
                    px_probe,
                    int(round(y1 - z_fg_bot * L)),
                ],
            })
    return rulers


def _compute_monotonic_ruler_penalty(violations: list[str]) -> tuple[float, float]:
    """Compute strictly monotonic per-zone ruler penalty so making a missing/dark feature visible
    NEVER scores worse than leaving it completely missing!
    - Missing semantic zone: 12.0 pts (2.0 cap units)
    - Visible semantic zone with k>=1 sub-errors: 5.5 + 1.8*(k-1), capped at 10.0 pts (1.55 cap units)
    All detailed sub-violations remain in contractViolations and 0 violations is still strictly required to pass.
    """
    if not violations:
        return 0.0, 0.0
    grouped: dict[str, list[str]] = {}
    for idx, v in enumerate(violations):
        s = str(v)
        if "RULER[" in s and "]" in s:
            zkey = s.split("RULER[", 1)[1].split("]", 1)[0].strip() or f"v_{idx}"
        else:
            zkey = f"other_{idx}"
        grouped.setdefault(zkey, []).append(s)
    total_pts = 0.0
    total_units = 0.0
    for zkey, errs in grouped.items():
        if any("missing semantic zone" in e.lower() for e in errs):
            total_pts += 12.0
            total_units += 2.0
        else:
            k = len(errs)
            total_pts += min(10.0, 5.5 + 1.8 * (k - 1))
            total_units += min(1.55, 0.90 + 0.25 * (k - 1))
    return round(min(38.0, total_pts), 2), round(total_units, 3)


def _compare_side_internal_rulers(
    ref_rulers: list[dict[str, Any]],
    ren_rulers: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compare auto-extracted BLUE/GREEN internal rulers between Reference and Render, producing hard contract checks."""
    ren_by_id = {r["id"]: r for r in ren_rulers}
    comparisons: list[dict[str, Any]] = []
    violations: list[str] = []

    for rr in ref_rulers:
        rid = rr["id"]
        # Pair by nearest (uProbe, zoneBotZOverLen) within same material zone so disjoint clusters never collide
        same_z = [
            x for x in ren_rulers
            if x["zone"] == rr["zone"]
            and abs(x["uProbe"] - rr["uProbe"]) < 0.16
            and abs(x["zoneBotZOverLen"] - rr["zoneBotZOverLen"]) < 0.12
        ]
        cand = None
        if same_z:
            same_z.sort(key=lambda x: math.hypot(x["uProbe"] - rr["uProbe"], x["zoneBotZOverLen"] - rr["zoneBotZOverLen"]))
            cand = same_z[0]
        elif rid in ren_by_id and abs(ren_by_id[rid]["uProbe"] - rr["uProbe"]) < 0.22:
            cand = ren_by_id[rid]
        if cand is None:
            violations.append(f"RULER[{rid}]: missing semantic zone in render (ref u={rr['uRange']})")
            comparisons.append({"id": rid, "status": "missing", "ref": rr})
            continue

        item_errs: list[str] = []
        # 1. Check the vertical offset at the interface.
        dz_bot = round(cand["zoneBotZOverLen"] - rr["zoneBotZOverLen"], 4)
        if abs(dz_bot) > 0.018:
            direction = "too high" if dz_bot > 0 else "too low"
            item_errs.append(f"zone_bottom {direction} by {abs(dz_bot):.3f}L (render {cand['zoneBotZOverLen']:.3f} vs ref {rr['zoneBotZOverLen']:.3f})")

        # 2. BLUE:GREEN vertical height split ratio check (Astra 6.2 core metric!)
        ratio_rel_err = None
        if rr["upperToLowerRatio"] is not None and cand["upperToLowerRatio"] is not None:
            r_ref = rr["upperToLowerRatio"]
            r_ren = cand["upperToLowerRatio"]
            ratio_rel_err = round((r_ren - r_ref) / max(0.05, r_ref) * 100.0, 1)
            if abs(ratio_rel_err) > 15.0:
                item_errs.append(
                    f"BLUE:GREEN vertical ratio mismatch {r_ren:.2f} vs ref {r_ref:.2f} ({ratio_rel_err:+.1f}%)"
                )

        # 3. Zone vertical thickness check
        if rr["zoneHeightOverLen"] > 0.025:
            zh_err = (cand["zoneHeightOverLen"] - rr["zoneHeightOverLen"]) / rr["zoneHeightOverLen"] * 100.0
            if abs(zh_err) > 18.0:
                item_errs.append(
                    f"zone height {cand['zoneHeightOverLen']:.3f}L vs ref {rr['zoneHeightOverLen']:.3f}L ({zh_err:+.1f}%)"
                )

        # 4. BLUE leading-edge slant angle check
        d_blue_ang = round(cand["leadingEdgeSlantDeg"] - rr["leadingEdgeSlantDeg"], 1)
        if rr["zoneHeightOverLen"] > 0.035 and abs(d_blue_ang) > 8.0:
            item_errs.append(
                f"BLUE leading-edge slant {cand['leadingEdgeSlantDeg']:+.1f}deg vs ref {rr['leadingEdgeSlantDeg']:+.1f}deg"
            )

        # 5. GREEN lower-armor seam slant angle check
        d_green_ang = None
        if rr["lowerSeamSlantDeg"] is not None and cand["lowerSeamSlantDeg"] is not None:
            d_green_ang = round(cand["lowerSeamSlantDeg"] - rr["lowerSeamSlantDeg"], 1)
            if abs(d_green_ang) > 6.5:
                item_errs.append(
                    f"GREEN lower-seam slant {cand['lowerSeamSlantDeg']:+.1f}deg vs ref {rr['lowerSeamSlantDeg']:+.1f}deg"
                )

        for e in item_errs:
            violations.append(f"RULER[{rid}]: {e}")
        comparisons.append({
            "id": rid,
            "passed": len(item_errs) == 0,
            "refUpperToLowerRatio": rr["upperToLowerRatio"],
            "renderUpperToLowerRatio": cand["upperToLowerRatio"],
            "ratioRelErrPct": ratio_rel_err,
            "refZoneBotZ": rr["zoneBotZOverLen"],
            "renderZoneBotZ": cand["zoneBotZOverLen"],
            "zoneBotDeltaL": dz_bot,
            "refBlueSlantDeg": rr["leadingEdgeSlantDeg"],
            "renderBlueSlantDeg": cand["leadingEdgeSlantDeg"],
            "refGreenSeamSlantDeg": rr["lowerSeamSlantDeg"],
            "renderGreenSeamSlantDeg": cand["lowerSeamSlantDeg"],
            "errors": item_errs,
        })
    return comparisons, violations


def _box_blur_2d(img: np.ndarray, radius: int = 2) -> np.ndarray:
    """Fast separable box blur for smooth Shape-from-Shading gradient extraction (suppresses micro-noise)."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    p = np.pad(img.astype(np.float32), ((0, 0), (radius, radius)), mode="edge")
    z0 = np.zeros((p.shape[0], 1), dtype=np.float32)
    cs = np.concatenate([z0, np.cumsum(p, axis=1, dtype=np.float32)], axis=1)
    hb = (cs[:, k:] - cs[:, :-k]) / float(k)
    pv = np.pad(hb, ((radius, radius), (0, 0)), mode="edge")
    z1 = np.zeros((1, pv.shape[1]), dtype=np.float32)
    csv = np.concatenate([z1, np.cumsum(pv, axis=0, dtype=np.float32)], axis=0)
    return (csv[k:, :] - csv[:-k, :]) / float(k)


def _detect_local_hotspots(
    r_arr: np.ndarray,
    o_arr: np.ndarray,
    r_mask: np.ndarray,
    o_mask: np.ndarray,
    r_edges: np.ndarray,
    o_edges_tol: np.ndarray,
    *,
    patch_sz: int = 44,
    stride: int = 20,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Slide a local patch detector across the aligned view to auto-find the exact Top-K defects a human would circle!
    Combines 4 complementary physical cues:
      1. Local boundary silhouette error (catches pointy pod noses, wrong winglet sweep, missing bulwark notch)
      2. Local interior structural edge loss (catches missing 4-slot vents, missing 3-tier stern seams)
      3. Local luminance and color polarity error
      4. Layer G — 3D Surface Shading-Curvature / Reflection-Structure Diff (Local Zero-Mean NCC + Smoothed
         Shape-from-Shading Luminance Gradient Cosine): catches flat vertical slabs masquerading as curved
         cylindrical/conical shells even when silhouette AND average grey brightness are identical!
    """
    h, w, _ = r_arr.shape
    union_m = r_mask | o_mask
    if not union_m.any():
        return []
    ys_u, xs_u = np.where(union_m)
    ux0, ux1, uy0, uy1 = int(xs_u.min()), int(xs_u.max()), int(ys_u.min()), int(ys_u.max())
    uspan_x = max(1, ux1 - ux0)
    uspan_y = max(1, uy1 - uy0)

    r_lum = 0.299 * r_arr[:, :, 0] + 0.587 * r_arr[:, :, 1] + 0.114 * r_arr[:, :, 2]
    o_lum = 0.299 * o_arr[:, :, 0] + 0.587 * o_arr[:, :, 1] + 0.114 * o_arr[:, :, 2]
    # Smoothed Shape-from-Shading luminance gradient fields (captures macro 3D surface curvature / reflection flow!)
    r_s = _box_blur_2d(r_lum, radius=2)
    o_s = _box_blur_2d(o_lum, radius=2)
    rs_gx, rs_gy, _ = _sobel_xy(r_s)
    os_gx, os_gy, _ = _sobel_xy(o_s)
    # Remove global view brightness bias so local polarity/color anomalies pop cleanly
    inter_m = r_mask & o_mask
    inner_m = _erode_mask(inter_m, radius=3)
    if inter_m.sum() > 50:
        lum_bias = float(o_lum[inter_m].mean() - r_lum[inter_m].mean())
    else:
        lum_bias = 0.0
    color_diff = np.sqrt(
        0.30 * (o_arr[:, :, 0] - r_arr[:, :, 0]) ** 2
        + 0.59 * (o_arr[:, :, 1] - r_arr[:, :, 1]) ** 2
        + 0.11 * (o_arr[:, :, 2] - r_arr[:, :, 2]) ** 2
    )
    lum_err = np.abs((o_lum - lum_bias) - r_lum)
    sil_err = (r_mask ^ o_mask).astype(np.float32)
    miss_edge = (r_edges & (~o_edges_tol)).astype(np.float32)

    candidates: list[dict[str, Any]] = []
    for y in range(max(0, uy0 - 8), min(h - patch_sz, uy1 + 8) + 1, stride):
        for x in range(max(0, ux0 - 8), min(w - patch_sz, ux1 + 8) + 1, stride):
            pm = union_m[y : y + patch_sz, x : x + patch_sz]
            cov = float(pm.mean())
            if cov < 0.18:
                continue
            im = inter_m[y : y + patch_sz, x : x + patch_sz]
            in_m = inner_m[y : y + patch_sz, x : x + patch_sz]
            sil_score = float(sil_err[y : y + patch_sz, x : x + patch_sz].mean())
            edge_score = float(miss_edge[y : y + patch_sz, x : x + patch_sz].mean()) * 4.2
            shading_score = 0.0
            if im.sum() > 25:
                col_score = float(color_diff[y : y + patch_sz, x : x + patch_sz][im].mean()) / 95.0
                pol_score = float(lum_err[y : y + patch_sz, x : x + patch_sz][im].mean()) / 75.0
                signed_lum = float(((o_lum - lum_bias) - r_lum)[y : y + patch_sz, x : x + patch_sz][im].mean())
                # Layer G: 3D Surface Shading-Curvature / Reflection-Structure Diff (Flat slab vs Curved cylinder!)
                if in_m.sum() > 45:
                    rp = r_s[y : y + patch_sz, x : x + patch_sz][in_m]
                    op = o_s[y : y + patch_sz, x : x + patch_sz][in_m]
                    r_std = float(rp.std())
                    o_std = float(op.std())
                    # Trigger only when reference (or render) actually has meaningful 3D shading curvature (std >= 6)
                    if max(r_std, o_std) >= 6.0:
                        if min(r_std, o_std) < 2.2:
                            # One side is completely flat (slab!) while the other has strong curved shading (cylinder!)
                            ncc_err = 0.92
                        else:
                            r_zm = rp - rp.mean()
                            o_zm = op - op.mean()
                            ncc = float(np.dot(r_zm, o_zm)) / max(1e-4, float(np.linalg.norm(r_zm) * np.linalg.norm(o_zm)))
                            ncc_err = max(0.0, min(1.0, (1.0 - ncc) * 0.65))
                        # Smoothed luminance gradient direction agreement (captures direction of 3D surface roll-off!)
                        rgx_p = rs_gx[y : y + patch_sz, x : x + patch_sz][in_m]
                        rgy_p = rs_gy[y : y + patch_sz, x : x + patch_sz][in_m]
                        ogx_p = os_gx[y : y + patch_sz, x : x + patch_sz][in_m]
                        ogy_p = os_gy[y : y + patch_sz, x : x + patch_sz][in_m]
                        rmg = np.sqrt(rgx_p * rgx_p + rgy_p * rgy_p)
                        omg = np.sqrt(ogx_p * ogx_p + ogy_p * ogy_p)
                        active_g = (rmg > 4.0) | (omg > 4.0)
                        if int(active_g.sum()) >= 16:
                            dot_g = rgx_p[active_g] * ogx_p[active_g] + rgy_p[active_g] * ogy_p[active_g]
                            den_g = np.maximum(1e-4, rmg[active_g] * omg[active_g])
                            # When render gradient vanishes on a flat slab, cos defaults toward 0 -> high curvature error
                            valid_both = (rmg[active_g] > 3.0) & (omg[active_g] > 3.0)
                            g_cos = np.where(valid_both, dot_g / den_g, 0.0)
                            grad_err = max(0.0, min(1.0, float((1.0 - g_cos).mean()) * 0.55))
                        else:
                            grad_err = ncc_err * 0.7
                        # Weight by actual reference shading contrast so uniform matte zones don't false-alarm
                        contrast_w = min(1.0, max(r_std, o_std) / 18.0)
                        shading_score = contrast_w * (0.55 * ncc_err + 0.45 * grad_err)
            else:
                col_score, pol_score, signed_lum = 0.0, 0.0, 0.0

            total = 0.34 * sil_score + 0.24 * max(col_score, pol_score) + 0.18 * edge_score + 0.24 * shading_score
            if total < 0.13:
                continue
            # Classify dominant defect reason
            if sil_score >= max(col_score, pol_score, shading_score * 0.95) and sil_score >= edge_score * 0.9:
                reason = "silhouette_shape_mismatch"
            elif shading_score >= max(col_score, pol_score, edge_score * 0.85) and shading_score >= 0.28:
                reason = "3d_surface_shading_curvature_mismatch"
            elif edge_score >= col_score and edge_score >= pol_score:
                reason = "missing_local_detail_or_tiers"
            elif signed_lum < -18:
                reason = "local_too_dark_or_hollow"
            elif signed_lum > 18:
                reason = "local_too_bright_or_washed"
            else:
                reason = "local_color_region_mismatch"

            cx = x + patch_sz // 2
            cy = y + patch_sz // 2
            candidates.append({
                "box": [x, y, x + patch_sz, y + patch_sz],
                "u": round(max(0.0, min(1.0, (cx - ux0) / uspan_x)), 3),
                "v": round(max(0.0, min(1.0, 1.0 - (cy - uy0) / uspan_y)), 3),
                "severity": round(total * 100.0, 1),
                "reason": reason,
            })

    # Non-maximum suppression so returned hotspots highlight distinct regions (just like human red circles!)
    candidates.sort(key=lambda c: c["severity"], reverse=True)
    picked: list[dict[str, Any]] = []
    min_dist = patch_sz * 0.95
    for cand in candidates:
        cx = 0.5 * (cand["box"][0] + cand["box"][2])
        cy = 0.5 * (cand["box"][1] + cand["box"][3])
        if all(math.hypot(cx - 0.5 * (p["box"][0] + p["box"][2]), cy - 0.5 * (p["box"][1] + p["box"][3])) >= min_dist for p in picked):
            picked.append(cand)
            if len(picked) >= top_k:
                break
    return picked


def _fit_id_image_to_crop(
    id_im: Image.Image,
    bbox: tuple[int, int, int, int],
    *,
    size: int = 512,
    pad: int = 24,
) -> np.ndarray:
    """Apply the exact same tight-crop + scale transform as `_tight_crop_fit` to a Part-ID PNG using NEAREST."""
    rgb = id_im.convert("RGB")
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(rgb.width - 1, int(x0)))
    y0 = max(0, min(rgb.height - 1, int(y0)))
    x1 = max(x0, min(rgb.width - 1, int(x1)))
    y1 = max(y0, min(rgb.height - 1, int(y1)))
    sub = rgb.crop((x0, y0, x1 + 1, y1 + 1))
    sw, sh = sub.size
    sc = (size - 2 * pad) / max(1, max(sw, sh))
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    sub_r = sub.resize((nw, nh), Image.NEAREST)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(sub_r, (ox, oy))
    arr = np.array(canvas, dtype=np.int32)
    return arr[:, :, 0] + (arr[:, :, 1] << 8) + (arr[:, :, 2] << 16)


def _attribute_box_to_parts(
    part_id_grid: np.ndarray | None,
    box: list[int] | tuple[int, int, int, int],
    legend: dict[str, str] | None,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Attribute a 2D pixel box `[x0, y0, x1, y1]` directly to the visible 3D source part(s) via Part-ID G-buffer."""
    if part_id_grid is None or not legend:
        return []
    h, w = part_id_grid.shape
    x0 = max(0, min(w - 1, int(box[0])))
    y0 = max(0, min(h - 1, int(box[1])))
    x1 = max(x0 + 1, min(w, int(box[2])))
    y1 = max(y0 + 1, min(h, int(box[3])))
    patch = part_id_grid[y0:y1, x0:x1]
    nz = patch[patch > 0]
    if nz.size == 0:
        return []
    vals, cnts = np.unique(nz, return_counts=True)
    order = np.argsort(-cnts)
    total = float(nz.size)
    out: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        pid = int(vals[idx])
        pname = str(legend.get(str(pid)) or legend.get(pid) or f"PartID_{pid}")
        pct = round(float(cnts[idx]) / total * 100.0, 1)
        if pct >= 4.0:
            out.append({"part": pname, "partId": pid, "coveragePct": pct})
    return out


def compute_dual_layer_diff(
    render_views: dict[str, str],
    ref_image_path: str,
    out_sheet_path: str | Path,
    *,
    quadrants: dict[str, list[int]] | None = None,
    tile_size: int = 512,
    part_id_views: dict[str, str] | None = None,
    part_id_legend: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute 1:1 Outer Silhouette Diff (RED/CYAN) + Symmetric Oriented Interior Edge Recall/Precision/F1
    + Material-Zone Mask Diff + Part-ID Attributed Hotspots & 4x Zoom Strip!"""
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)

    ordered = [k for k in ("top", "side", "front", "iso") if k in render_views and Path(render_views[k]).is_file()]
    if not ordered:
        raise ValueError("No valid render_views provided for dual-layer diff")

    sz = max(320, min(768, int(tile_size)))
    sheet = Image.new("RGB", (sz * 3, sz * len(ordered)), (20, 22, 28))
    per_view: dict[str, Any] = {}
    actionable: list[str] = []
    sil_scores: list[float] = []
    edge_scores: list[float] = []
    color_scores: list[float] = []
    all_contract_violations: list[str] = []
    worst_zoom_rows: list[tuple[float, str, Image.Image, Image.Image, dict[str, Any]]] = []

    for row_idx, key in enumerate(ordered):
        r_can, r_mask, _ = _tight_crop_fit(quads[key], size=sz, is_ref=True)
        o_can, o_mask, o_bbox = _tight_crop_fit(_open_rgb(render_views[key]), size=sz, is_ref=False)
        part_id_grid: np.ndarray | None = None
        if part_id_views and key in part_id_views and Path(part_id_views[key]).is_file():
            try:
                part_id_grid = _fit_id_image_to_crop(_open_rgb(part_id_views[key]), o_bbox, size=sz, pad=24)
            except Exception:
                part_id_grid = None

        # Layer A: Outer Silhouette IoU
        inter = int((r_mask & o_mask).sum())
        union = int((r_mask | o_mask).sum())
        sil_iou = float(inter) / max(1, union)
        missing_mask = r_mask & (~o_mask)
        excess_mask = (~r_mask) & o_mask
        missing_frac = float(missing_mask.sum()) / max(1, int(r_mask.sum()))
        excess_frac = float(excess_mask.sum()) / max(1, int(r_mask.sum()))

        # Layer B: ORIENTED Interior Structural Edge Recall (catches BOTH missing seams AND wrong / vs \ tier slant angles!)
        r_arr = np.array(r_can, dtype=np.float32)
        o_arr = np.array(o_can, dtype=np.float32)
        r_gray = 0.299 * r_arr[:, :, 0] + 0.587 * r_arr[:, :, 1] + 0.114 * r_arr[:, :, 2]
        o_gray = 0.299 * o_arr[:, :, 0] + 0.587 * o_arr[:, :, 1] + 0.114 * o_arr[:, :, 2]

        inner_overlap = _erode_mask(r_mask & o_mask, radius=5)
        rgx, rgy, rmag = _sobel_xy(r_gray)
        ogx, ogy, omag = _sobel_xy(o_gray)
        r_edges = (rmag > 0.25) & inner_overlap
        o_edges = (omag > 0.22) & inner_overlap
        # Check BOTH proximity AND edge orientation alignment (|cos(angle)| >= 0.65 -> within ~48 deg)
        # so a wrong forward-leaning (\) tier NEVER falsely matches a backward-leaning (/) tier!
        r_norm = np.maximum(1e-4, np.sqrt(rgx * rgx + rgy * rgy))
        o_norm = np.maximum(1e-4, np.sqrt(ogx * ogx + ogy * ogy))
        # Smooth render gradient field slightly (3x3 box) for ±3px spatial tolerance while preserving angle!
        ogx_s = (
            np.pad(ogx, 1)[0:-2, 1:-1] + np.pad(ogx, 1)[2:, 1:-1]
            + np.pad(ogx, 1)[1:-1, 0:-2] + np.pad(ogx, 1)[1:-1, 2:] + ogx
        ) / 5.0
        ogy_s = (
            np.pad(ogy, 1)[0:-2, 1:-1] + np.pad(ogy, 1)[2:, 1:-1]
            + np.pad(ogy, 1)[1:-1, 0:-2] + np.pad(ogy, 1)[1:-1, 2:] + ogy
        ) / 5.0
        os_norm = np.maximum(1e-4, np.sqrt(ogx_s * ogx_s + ogy_s * ogy_s))
        ori_cos = np.abs((rgx * ogx_s + rgy * ogy_s) / (r_norm * os_norm))
        o_edges_tol = _dilate_mask(o_edges, radius=4) & (ori_cos >= 0.62)
        missing_interior_edges = r_edges & (~o_edges_tol)
        r_edge_cnt = int(r_edges.sum())
        matched_edge_cnt = int((r_edges & o_edges_tol).sum())
        interior_recall = float(matched_edge_cnt) / max(1, r_edge_cnt) if r_edge_cnt > 15 else 1.0

        # Symmetric Interior Edge Precision (penalizes spurious hard-splice/boxy edges not present in blueprint!)
        rgx_s = (
            np.pad(rgx, 1)[0:-2, 1:-1] + np.pad(rgx, 1)[2:, 1:-1]
            + np.pad(rgx, 1)[1:-1, 0:-2] + np.pad(rgx, 1)[1:-1, 2:] + rgx
        ) / 5.0
        rgy_s = (
            np.pad(rgy, 1)[0:-2, 1:-1] + np.pad(rgy, 1)[2:, 1:-1]
            + np.pad(rgy, 1)[1:-1, 0:-2] + np.pad(rgy, 1)[1:-1, 2:] + rgy
        ) / 5.0
        rs_norm = np.maximum(1e-4, np.sqrt(rgx_s * rgx_s + rgy_s * rgy_s))
        ori_cos_rev = np.abs((ogx * rgx_s + ogy * rgy_s) / (o_norm * rs_norm))
        r_edges_tol = _dilate_mask(r_edges, radius=4) & (ori_cos_rev >= 0.62)
        o_edge_cnt = int(o_edges.sum())
        matched_o_cnt = int((o_edges & r_edges_tol).sum())
        interior_precision = float(matched_o_cnt) / max(1, o_edge_cnt) if o_edge_cnt > 15 else 1.0
        interior_f1 = (
            (2.0 * interior_recall * interior_precision / max(1e-6, interior_recall + interior_precision))
            if (r_edge_cnt > 15 or o_edge_cnt > 15)
            else 1.0
        )
        # Balanced edge score blends recall + F1 so extra blocky splice seams hurt instead of being free!
        balanced_edge = 0.55 * interior_recall + 0.45 * interior_f1

        # Layer C: Perceptual Tone & Color Fidelity inside overlap
        overlap_px = int(inner_overlap.sum())
        if overlap_px > 40:
            r_px = r_arr[inner_overlap]
            o_px = o_arr[inner_overlap]
            # Weighted perceptual RGB delta (normalized to 0..100%)
            dr = o_px[:, 0] - r_px[:, 0]
            dg = o_px[:, 1] - r_px[:, 1]
            db = o_px[:, 2] - r_px[:, 2]
            percep_err = np.sqrt(0.30 * dr * dr + 0.59 * dg * dg + 0.11 * db * db)
            mean_rgb_delta = float(percep_err.mean())
            color_match = max(0.0, 1.0 - mean_rgb_delta / 110.0)
            mean_shift: list[float] | None = [round(float(dr.mean()), 1), round(float(dg.mean()), 1), round(float(db.mean()), 1)]
            ref_mean_rgb: list[float] | None = [round(float(r_px[:, i].mean()), 2) for i in range(3)]
            ren_mean_rgb: list[float] | None = [round(float(o_px[:, i].mean()), 2) for i in range(3)]
            ref_mean_lum: float | None = round(float(r_gray[inner_overlap].mean()), 2)
            ren_mean_lum: float | None = round(float(o_gray[inner_overlap].mean()), 2)
        else:
            mean_rgb_delta = 0.0
            color_match = 0.0
            mean_shift = None
            ref_mean_rgb = None
            ren_mean_rgb = None
            ref_mean_lum = None
            ren_mean_lum = None

        # Composite Dual-Layer Diff visual panel
        d_arr = np.full((sz, sz, 3), 24, dtype=np.uint8)
        d_arr[r_mask & o_mask] = (205, 214, 224)
        d_arr[r_edges & o_edges_tol] = (75, 190, 120)
        d_arr[missing_mask] = (232, 62, 62)
        d_arr[excess_mask] = (48, 212, 228)
        d_arr[_dilate_mask(missing_interior_edges, radius=1)] = (255, 210, 35)

        d_im = Image.fromarray(d_arr)
        draw = ImageDraw.Draw(d_im)
        draw.rectangle((0, 0, sz, 28), fill=(16, 18, 24))
        draw.text(
            (8, 7),
            f"{key.upper()} Sil:{sil_iou*100:.1f}% Edge:{interior_recall*100:.1f}% Col:{color_match*100:.1f}% [R/C/Y]",
            fill=(250, 248, 190),
        )

        ys_r, xs_r = np.where(r_mask)
        rx0, rx1 = (int(xs_r.min()), int(xs_r.max())) if len(xs_r) else (0, sz - 1)
        rspan = max(1, rx1 - rx0)
        view_notes: list[str] = []
        for label, m_err in (("missing(RED)", missing_mask), ("excess(CYAN)", excess_mask), ("missing_seams(YELLOW)", missing_interior_edges)):
            eys, exs = np.where(m_err)
            if len(exs) > (45 if "seam" in label else 120):
                u_med = float(np.median(exs) - rx0) / rspan
                u_min = max(0.0, float(np.percentile(exs, 15) - rx0) / rspan)
                u_max = min(1.0, float(np.percentile(exs, 85) - rx0) / rspan)
                zone = "left" if u_med < 0.33 else ("center" if u_med < 0.67 else "right")
                view_notes.append(f"{label} around {zone} (u={u_min:.2f}..{u_max:.2f})")
        if mean_shift is not None and max(map(abs, mean_shift)) > 8:
            view_notes.append(f"tone_shift dRGB={mean_shift}")

        # Layer D: Universal Per-Chromatic-Cluster Semantic Zone Mask IoU (discovered directly from Reference!)
        r_zones, ref_protos = _segment_universal_zones(r_arr, r_mask)
        o_zones, _ = _segment_universal_zones(o_arr, o_mask, prototypes=ref_protos)
        zone_metrics: dict[str, Any] = {}
        for zname in [str(pr["name"]) for pr in ref_protos] + ["darkNeutral"]:
            rm = r_zones.get(zname)
            om = o_zones.get(zname)
            if rm is None or om is None:
                continue
            rcnt, ocnt = int(rm.sum()), int(om.sum())
            if rcnt > 80 or ocnt > 120:
                ziou = float((rm & om).sum()) / max(1, int((rm | om).sum()))
                area_ratio = float(ocnt) / max(1, rcnt) if rcnt > 40 else 9.9
                zone_metrics[zname] = {
                    "iouPct": round(ziou * 100.0, 1),
                    "areaRatio": round(area_ratio, 2),
                }
                if area_ratio > 1.38 and ocnt > 180:
                    view_notes.append(f"material_{zname} excess ({area_ratio:.2f}x blueprint area)")
                elif area_ratio < 0.65 and rcnt > 180:
                    view_notes.append(f"material_{zname} under-represented ({area_ratio:.2f}x blueprint area)")

        # Layer E: Auto-Red-Box Local Anomaly Hotspots (literally auto-circles top defects like a human reviewer!)
        hotspots = _detect_local_hotspots(r_arr, o_arr, r_mask, o_mask, r_edges, o_edges_tol, patch_sz=max(36, sz // 11), stride=max(16, sz // 26), top_k=4)
        o_annotated = o_can.copy()
        odraw = ImageDraw.Draw(o_annotated)
        for hi, hs in enumerate(hotspots):
            bx0, by0, bx1, by1 = hs["box"]
            odraw.rectangle((bx0, by0, bx1, by1), outline=(245, 55, 55), width=2)
            odraw.rectangle((bx0, max(0, by0 - 14), bx0 + 22, by0), fill=(245, 55, 55))
            odraw.text((bx0 + 3, max(0, by0 - 13)), f"#{hi+1}", fill=(255, 255, 255))
            if key in ("top", "side", "front"):
                # Expand slightly for context in 4x zoom strip
                pad_z = 16
                cx0, cy0 = max(0, bx0 - pad_z), max(0, by0 - pad_z)
                cx1, cy1 = min(sz, bx1 + pad_z), min(sz, by1 + pad_z)
                worst_zoom_rows.append((hs["severity"], f"{key.upper()} #{hi+1}", r_can.crop((cx0, cy0, cx1, cy1)), o_can.crop((cx0, cy0, cx1, cy1)), hs))

        # Layer F: Universal Auto BLUE/GREEN Internal Control Rulers (using Reference's exact discovered chromatic prototypes!)
        r_annotated = r_can.copy()
        ruler_comparisons: list[dict[str, Any]] = []
        ruler_violations: list[str] = []
        if key == "side":
            ref_rulers = _extract_side_internal_rulers(r_arr, r_mask, rgx, rgy, rmag, prototypes=ref_protos)
            ren_rulers = _extract_side_internal_rulers(o_arr, o_mask, ogx, ogy, omag, prototypes=ref_protos)
            ruler_comparisons, ruler_violations = _compare_side_internal_rulers(ref_rulers, ren_rulers)
            all_contract_violations.extend(ruler_violations)
            view_notes.extend(ruler_violations)
            # Draw auto-extracted BLUE & GREEN rulers directly on Ref and Render columns!
            rdraw = ImageDraw.Draw(r_annotated)
            for rr in ref_rulers:
                bx0, by0, bx1, by1 = rr["blueLinePx"]
                gx0, gy0, gx1, gy1 = rr["greenLinePx"]
                rdraw.line((bx0, by0, bx1, by1), fill=(30, 175, 255), width=3)
                if gy1 - gy0 >= 6:
                    rdraw.line((gx0, gy0, gx1, gy1), fill=(80, 235, 95), width=3)
                if rr["upperToLowerRatio"] is not None:
                    rdraw.text((max(4, int(bx0) - 22), max(2, int(by0) - 14)), f"B/G:{rr['upperToLowerRatio']:.2f}", fill=(20, 120, 220))
            for cr in ren_rulers:
                bx0, by0, bx1, by1 = cr["blueLinePx"]
                gx0, gy0, gx1, gy1 = cr["greenLinePx"]
                odraw.line((bx0, by0, bx1, by1), fill=(30, 175, 255), width=3)
                if gy1 - gy0 >= 6:
                    odraw.line((gx0, gy0, gx1, gy1), fill=(80, 235, 95), width=3)
                if cr["upperToLowerRatio"] is not None:
                    odraw.text((max(4, int(bx0) - 22), max(2, int(by0) - 14)), f"B/G:{cr['upperToLowerRatio']:.2f}", fill=(20, 120, 220))

        # Layer H: Directional Top/Bottom Envelope & Excess-Dark-Band Diagnostics (100% Zero-LLM!)
        ry_idx, rx_idx = np.where(r_mask)
        oy_idx, ox_idx = np.where(o_mask)
        env_diag: dict[str, Any] = {}
        if len(ry_idx) > 20 and len(oy_idx) > 20:
            r_h = max(1, int(ry_idx.max()) - int(ry_idx.min()))
            r_w = max(1, int(rx_idx.max()) - int(rx_idx.min()))
            o_h = max(1, int(oy_idx.max()) - int(oy_idx.min()))
            o_w = max(1, int(ox_idx.max()) - int(ox_idx.min()))
            top_gap_pct = round((int(oy_idx.min()) - int(ry_idx.min())) / r_h * 100.0, 1)
            bot_gap_pct = round((int(ry_idx.max()) - int(oy_idx.max())) / r_h * 100.0, 1)
            ov = r_mask & o_mask
            excess_dark = ov & (o_gray < 58.0) & (r_gray > 108.0)
            excess_dark_pct = round(float(excess_dark.sum()) / max(1, int(ov.sum())) * 100.0, 2)
            env_diag = {
                "refHeightOverWidth": round(r_h / r_w, 3),
                "renderHeightOverWidth": round(o_h / o_w, 3),
                "topCrownTooLowPct": top_gap_pct,
                "bottomKeelTooShallowPct": bot_gap_pct,
                "excessDarkArtifactPct": excess_dark_pct,
            }
            if abs(top_gap_pct) >= 6.0:
                dir_s = "偏低" if top_gap_pct > 0 else "偏高"
                view_notes.append(f"envelope_top: 上缘峰顶{dir_s} {abs(top_gap_pct):.1f}%（需调整上沿 Z 高度）")
            if abs(bot_gap_pct) >= 6.0:
                dir_s = "偏浅" if bot_gap_pct > 0 else "偏深"
                view_notes.append(f"envelope_bottom: 底部龙骨/下缘{dir_s} {abs(bot_gap_pct):.1f}%（需调整底部 Z 纵深）")
            if excess_dark_pct >= 2.2:
                view_notes.append(f"excess_dark_artifact: 检出 {excess_dark_pct:.1f}% 异常黑斑/黑底台阶（法线翻转或多余深黑阴影块）")

        enriched_hotspots: list[dict[str, Any]] = []
        for hs in hotspots:
            hs_copy = dict(hs)
            bx = hs_copy.get("box")
            if isinstance(bx, (list, tuple)) and len(bx) == 4:
                hs_copy["box"] = [int(v) for v in bx]
                hs_copy["boxNorm"] = [
                    round(int(bx[0]) / float(sz), 3),
                    round(int(bx[1]) / float(sz), 3),
                    round(int(bx[2]) / float(sz), 3),
                    round(int(bx[3]) / float(sz), 3),
                ]
                sp = _attribute_box_to_parts(part_id_grid, bx, part_id_legend)
                if sp:
                    hs_copy["sourceParts"] = sp
            enriched_hotspots.append(hs_copy)

        per_view[key] = {
            "silhouetteIoU": round(sil_iou * 100.0, 2),
            "missingSilhouettePct": round(missing_frac * 100.0, 2),
            "excessSilhouettePct": round(excess_frac * 100.0, 2),
            "interiorEdgeRecall": round(interior_recall * 100.0, 2),
            "interiorEdgePrecision": round(interior_precision * 100.0, 2),
            "interiorEdgeF1": round(interior_f1 * 100.0, 2),
            "edgeScore": round(balanced_edge * 100.0, 2),
            "colorMatchPct": round(color_match * 100.0, 2),
            "meanToneDeltaRGB": mean_shift,
            "refMeanRGB": ref_mean_rgb,
            "renderMeanRGB": ren_mean_rgb,
            "refMeanLum": ref_mean_lum,
            "renderMeanLum": ren_mean_lum,
            "overlapPixels": overlap_px,
            "renderTightCropBBox": [int(v) for v in o_bbox],
            "envelopeDiag": env_diag,
            "materialZones": zone_metrics,
            "internalRulers": ruler_comparisons,
            "contractViolations": ruler_violations,
            "autoHotspots": enriched_hotspots,
            "notes": view_notes,
        }
        if key in ("top", "side", "front"):
            sil_scores.append(sil_iou * 100.0)
            edge_scores.append(balanced_edge * 100.0)
            color_scores.append(color_match * 100.0)
        if ruler_violations:
            actionable.extend([f"{key}: {v}" for v in ruler_violations[:4]])
        if sil_iou < 0.92 or interior_recall < 0.72 or interior_precision < 0.65 or color_match < 0.78:
            actionable.extend([f"{key}: {n}" for n in view_notes[:2]])
        for hs in enriched_hotspots[:3]:
            if key in ("top", "side", "front", "iso"):
                parts_tag = ""
                if hs.get("sourceParts"):
                    p_str = ", ".join(f"{p['part']}({p['coveragePct']}%)" for p in hs["sourceParts"][:2])
                    parts_tag = f" [parts: {p_str}]"
                actionable.append(f"{key} hotspot(u={hs['u']},v={hs['v']}): {hs['reason']} (sev={hs['severity']}){parts_tag}")

        sheet.paste(r_annotated, (0, row_idx * sz))
        sheet.paste(o_annotated, (sz, row_idx * sz))
        sheet.paste(d_im, (sz * 2, row_idx * sz))

    out_p = Path(out_sheet_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_p, compress_level=1)

    # Save 4x Zoomed Worst-Patch Comparison Strip (Top-6 worst orthographic hotspots across Top/Side/Front!)
    worst_strip_path = None
    if worst_zoom_rows:
        worst_zoom_rows.sort(key=lambda item: item[0], reverse=True)
        picked_zoom = worst_zoom_rows[:6]
        zsz = 260
        strip = Image.new("RGB", (zsz * 2 + 24, len(picked_zoom) * (zsz + 28)), (18, 20, 26))
        sdraw = ImageDraw.Draw(strip)
        for zi, (_, tag, r_crop, o_crop, hs) in enumerate(picked_zoom):
            yoff = zi * (zsz + 28)
            sdraw.text((8, yoff + 6), f"{tag} | u={hs['u']}, v={hs['v']} | {hs['reason']} (sev={hs['severity']})", fill=(255, 220, 120))
            strip.paste(r_crop.resize((zsz, zsz), Image.LANCZOS), (8, yoff + 24))
            strip.paste(o_crop.resize((zsz, zsz), Image.LANCZOS), (zsz + 16, yoff + 24))
        w_p = out_p.with_name(out_p.stem + "_hotspots_4x.png")
        strip.save(w_p, compress_level=1)
        worst_strip_path = str(w_p)

    sil_avg = round(float(np.mean(sil_scores)), 2) if sil_scores else 0.0
    edge_avg = round(float(np.mean(edge_scores)), 2) if edge_scores else 0.0
    col_avg = round(float(np.mean(color_scores)), 2) if color_scores else 0.0
    ruler_penalty, _ = _compute_monotonic_ruler_penalty(all_contract_violations)
    strict_total = round(max(0.0, 0.50 * sil_avg + 0.25 * edge_avg + 0.25 * col_avg - ruler_penalty), 2)
    pass_threshold = 99.0

    # Compute zero-LLM auto tone correction multipliers across orthographic views so PBR shaders can converge in 1 pass
    avg_tone_delta = [0.0, 0.0, 0.0]
    n_tone = 0
    for k in ("top", "side", "front"):
        if k in per_view and isinstance(per_view[k].get("meanToneDeltaRGB"), list):
            td = per_view[k]["meanToneDeltaRGB"]
            for ci in range(3):
                avg_tone_delta[ci] += float(td[ci])
            n_tone += 1
    if n_tone > 0:
        avg_tone_delta = [round(v / n_tone, 1) for v in avg_tone_delta]
    auto_tone_mult = [round(max(0.75, min(1.30, 145.0 / max(45.0, 145.0 + d))), 3) for d in avg_tone_delta]

    return {
        "dualDiffSheetPath": str(out_p),
        "worstPatchStripPath": worst_strip_path,
        "passThreshold": pass_threshold,
        "overallScore": strict_total,
        "passed": (strict_total >= pass_threshold) and (len(all_contract_violations) == 0),
        "contractViolations": all_contract_violations,
        "orthoSilhouetteIoU": sil_avg,
        "orthoInteriorEdgeRecall": edge_avg,
        "orthoColorMatchPct": col_avg,
        "autoToneCorrection": {
            "meanOrthoToneDeltaRGB": avg_tone_delta,
            "recommendedAlbedoScaleRGB": auto_tone_mult,
        },
        "perView": per_view,
        "actionableFixes": actionable[:28],
    }


def _surface_tilt_heatmap(r_arr: np.ndarray, o_arr: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Visualize 3D surface reflection/curvature tilt mismatch (Shape-from-Shading) as a heatmap over the render.
    Highlights 90-deg shelf vs 132-deg sloped skirt, flat slab vs curved cylinder, and puffed convex blob vs concave gutter
    in bright RED/ORANGE so visual inspection AND Critic VLMs spot structural angle errors immediately!
    """
    r_lum = 0.299 * r_arr[:, :, 0] + 0.587 * r_arr[:, :, 1] + 0.114 * r_arr[:, :, 2]
    o_lum = 0.299 * o_arr[:, :, 0] + 0.587 * o_arr[:, :, 1] + 0.114 * o_arr[:, :, 2]
    rs = _box_blur_2d(r_lum, radius=2)
    os_ = _box_blur_2d(o_lum, radius=2)
    rgx, rgy, _ = _sobel_xy(rs)
    ogx, ogy, _ = _sobel_xy(os_)
    rmg = np.sqrt(rgx * rgx + rgy * rgy)
    omg = np.sqrt(ogx * ogx + ogy * ogy)
    dot = rgx * ogx + rgy * ogy
    den = np.maximum(1e-4, rmg * omg)
    active = mask & ((rmg > 4.0) | (omg > 4.0))
    both = mask & (rmg > 3.0) & (omg > 3.0)
    cos_sim = np.where(both, np.clip(dot / den, -1.0, 1.0), 0.0)
    err = np.where(active, np.clip((1.0 - cos_sim) * 0.55, 0.0, 1.0), 0.0)
    # Weight by gradient magnitude so flat uniform background stays calm
    strength = np.clip(np.maximum(rmg, omg) / 28.0, 0.0, 1.0)
    heat = np.clip(err * strength * 1.45, 0.0, 1.0)

    # Blend bright red/orange heatmap onto darkened grayscale render
    base_g = np.clip(o_lum * 0.65, 0, 255)
    out = np.stack([base_g, base_g, base_g], axis=2)
    out[:, :, 0] = np.clip(out[:, :, 0] * (1.0 - heat) + 255.0 * heat, 0, 255)
    out[:, :, 1] = np.clip(out[:, :, 1] * (1.0 - heat) + 55.0 * heat * (1.0 - 0.5 * heat), 0, 255)
    out[:, :, 2] = np.clip(out[:, :, 2] * (1.0 - heat) + 20.0 * heat, 0, 255)
    return Image.fromarray(out.astype(np.uint8))


def build_microscope_audit_sheet(
    render_views: dict[str, str],
    ref_image_path: str,
    out_sheet_path: str | Path,
    *,
    quadrants: dict[str, list[int]] | None = None,
    tile_size: int = 512,
    cell_size: int = 280,
) -> dict[str, Any]:
    """Generate an uncompressed 6-zone 4x Microscope Audit Grid (Ref | Render | 50/50 Overlay | 3D Tilt Heatmap).
    Systematically zooms into Bow, Mid-Flank, Stern, Top, Front, and Iso so ZERO local geometry/angle/reflection
    defects can hide behind global IoU scores!
    """
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)

    aligned: dict[str, tuple[Image.Image, Image.Image, np.ndarray, np.ndarray]] = {}
    for k in ("side", "top", "front", "iso"):
        if k in render_views and Path(render_views[k]).is_file():
            r_can, r_m, _ = _tight_crop_fit(quads[k], size=tile_size, is_ref=True)
            o_can, o_m, _ = _tight_crop_fit(_open_rgb(render_views[k]), size=tile_size, is_ref=False)
            aligned[k] = (r_can, o_can, r_m, o_m)

    rows_spec: list[tuple[str, Image.Image, Image.Image, np.ndarray]] = []
    if "side" in aligned:
        r_s, o_s, rm_s, om_s = aligned["side"]
        u_m = rm_s | om_s
        ys, xs = np.where(u_m)
        if len(xs) > 20:
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            span_x = max(1, x1 - x0)
            cy = (y0 + y1) // 2
            half_h = max(int((y1 - y0) * 0.68), int(span_x * 0.19))
            for zlabel, u0, u1 in (
                ("SIDE_LEFT (u=0.00..0.36)", 0.00, 0.36),
                ("SIDE_CENTER (u=0.20..0.68)", 0.20, 0.68),
                ("SIDE_RIGHT (u=0.56..1.00)", 0.56, 1.00),
            ):
                cx0 = max(0, int(x0 + u0 * span_x) - 8)
                cx1 = min(tile_size, int(x0 + u1 * span_x) + 8)
                cy0 = max(0, cy - half_h)
                cy1 = min(tile_size, cy + half_h)
                rows_spec.append((zlabel, r_s.crop((cx0, cy0, cx1, cy1)), o_s.crop((cx0, cy0, cx1, cy1)), (rm_s & om_s)[cy0:cy1, cx0:cx1]))
    for k, zlabel in (("front", "FRONT_FULL"), ("top", "TOP_FULL"), ("iso", "ISO_FULL")):
        if k in aligned:
            r_k, o_k, rm_k, om_k = aligned[k]
            rows_spec.append((zlabel, r_k, o_k, rm_k & om_k))

    if not rows_spec:
        raise ValueError("No valid orthographic renders available for microscope audit sheet")

    cs = max(200, min(420, int(cell_size)))
    hdr_h = 26
    pad = 8
    sheet_w = cs * 4 + pad * 5
    sheet_h = len(rows_spec) * (cs + hdr_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    zone_scores: dict[str, Any] = {}
    for ri, (label, r_crop, o_crop, inter_m) in enumerate(rows_spec):
        y_top = pad + ri * (cs + hdr_h + pad)
        r_rz = r_crop.resize((cs, cs), Image.LANCZOS)
        o_rz = o_crop.resize((cs, cs), Image.LANCZOS)
        m_rz = np.array(Image.fromarray((inter_m.astype(np.uint8) * 255)).resize((cs, cs), Image.NEAREST)) > 128

        r_arr = np.array(r_rz, dtype=np.float32)
        o_arr = np.array(o_rz, dtype=np.float32)
        # Col 3: Direct 50/50 Pixel Overlay (Ref ⊕ Render)
        overlay_im = Image.fromarray(np.clip(0.5 * r_arr + 0.5 * o_arr, 0, 255).astype(np.uint8))
        # Col 4: 3D Surface-Tilt / Shading-Curvature Heatmap
        heat_im = _surface_tilt_heatmap(r_arr, o_arr, m_rz)

        # Compute quantitative zone shading-curvature agreement
        r_lum = 0.299 * r_arr[:, :, 0] + 0.587 * r_arr[:, :, 1] + 0.114 * r_arr[:, :, 2]
        o_lum = 0.299 * o_arr[:, :, 0] + 0.587 * o_arr[:, :, 1] + 0.114 * o_arr[:, :, 2]
        if int(m_rz.sum()) > 50:
            r_zm = r_lum[m_rz] - r_lum[m_rz].mean()
            o_zm = o_lum[m_rz] - o_lum[m_rz].mean()
            ncc = float(np.dot(r_zm, o_zm)) / max(1e-4, float(np.linalg.norm(r_zm) * np.linalg.norm(o_zm)))
            zone_ncc_pct = round(max(0.0, min(100.0, (ncc + 1.0) * 50.0)), 1)
        else:
            zone_ncc_pct = 0.0
        zone_scores[label.split(" ")[0]] = {"shadingNccPct": zone_ncc_pct}

        draw.text(
            (pad, y_top + 5),
            f"{label}  |  Col1: Ref  |  Col2: Render  |  Col3: 50/50 Overlay  |  Col4: 3D Surface-Tilt Heatmap (NCC:{zone_ncc_pct}%)",
            fill=(248, 224, 130),
        )
        sheet.paste(r_rz, (pad, y_top + hdr_h))
        sheet.paste(o_rz, (pad * 2 + cs, y_top + hdr_h))
        sheet.paste(overlay_im, (pad * 3 + cs * 2, y_top + hdr_h))
        sheet.paste(heat_im, (pad * 4 + cs * 3, y_top + hdr_h))

    out_p = Path(out_sheet_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_p, compress_level=1)
    return {
        "microscopeSheetPath": str(out_p),
        "zones": zone_scores,
    }


def _detect_local_http_proxy() -> str | None:
    """Auto-detect local proxy (env or Windows Internet Settings if port is listening) for external Critic VLM calls."""
    import os
    import socket

    for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        val = (os.environ.get(k) or "").strip()
        if val:
            return val
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
            srv, _ = winreg.QueryValueEx(key, "ProxyServer")
            srv_s = str(srv or "").strip()
            if srv_s and ":" in srv_s and "=" not in srv_s:
                host, port_s = srv_s.rsplit(":", 1)
                with socket.create_connection((host, int(port_s)), timeout=0.4):
                    return f"http://{host}:{int(port_s)}"
    except Exception:
        pass
    return None


_CRITIC_PROMPT = (
    "You are an independent, ruthless AAA 3D hard-surface art director running inside AssetStudio's automated "
    "critic_audit gate. DO NOT run shell commands or modify files. Inspect the attached 4x Microscope Audit Grid "
    "(Col1=Reference, Col2=Render, Col3=50/50 Overlay, Col4=3D Surface-Tilt Heatmap where RED/ORANGE indicates "
    "3D surface angle/curvature mismatch) and the full dual-diff sheet.\n"
    "Check EVERY zone ruthlessly for:\n"
    "1. Obtuse vs Right-angle vs Acute structural junctions (e.g. sloped concave channel vs puffed convex blob or 90-deg shelf);\n"
    "2. Flat slab vs Curved cylindrical/conical reflection shading;\n"
    "3. Rib/fin/bevel thickness, swallowed details, boxy un-beveled edges, or Z-fighting/mesh tearing;\n"
    "4. Exact panel height splits, silhouette transitions, concentric symmetry, appendage sweep/angles, and stepped surface tiers.\n"
    "Output ONLY a valid JSON object (no markdown fences) with schema:\n"
    '{"criticScore": <0-100 int, brutal honest, 99+ only if near-identical>, '
    '"verdict": "<concise 1-2 sentence Chinese summary>", '
    '"defects": [{"zone": "<SIDE_LEFT|SIDE_CENTER|SIDE_RIGHT|FRONT|TOP|ISO>", '
    '"severity": "<P0|P1|P2>", '
    '"defect": "<exact visual error in Chinese>", '
    '"geometryFix": "<exact Blender Python geometry/modifier fix in Chinese>"}]}'
)

_OLLAMA_VISION_HINTS = (
    "qwen2.5vl", "qwen2-vl", "qwen3-vl", "llama3.2-vision", "minicpm-v",
    "gemma3", "llava", "pixtral", "internvl", "bakllava", "moondream", "vl",
)


def _extract_json_dict(raw_txt: str) -> dict[str, Any] | None:
    import json

    s = (raw_txt or "").strip()
    j0 = s.find("{")
    j1 = s.rfind("}")
    if j0 < 0 or j1 <= j0:
        return None
    try:
        obj = json.loads(s[j0 : j1 + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_local_cv_critic_report(
    dual_diff: dict[str, Any] | None,
    microscope: dict[str, Any] | None,
    interface_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """100% offline, zero-API, deterministic Local CV + 3D Interface Critic!
    Never expires, never costs money, never depends on GPT/cloud APIs.
    Synthesizes exact P0/P1/P2 defects from Silhouette IoU + Symmetric Oriented Interior Edges (Recall+Precision)
    + Layer F Blue/Green Rulers + Layer G 3D Surface-Tilt / Curvature NCC + Part-ID Attributed Hotspots
    + 3D Evaluated-Mesh BVH Interface Audit (step heights, proud panel offsets, floating parts, winding/doubleSided).
    """
    dd = dual_diff if isinstance(dual_diff, dict) else {}
    ms = microscope if isinstance(microscope, dict) else {}
    ia = interface_audit if isinstance(interface_audit, dict) else {}
    views = dd.get("perView") if isinstance(dd.get("perView"), dict) else (dd.get("views") if isinstance(dd.get("views"), dict) else {})
    zones = ms.get("zones") if isinstance(ms.get("zones"), dict) else {}
    violations = list(dd.get("contractViolations") or [])

    defects: list[dict[str, Any]] = []

    # 0. Direct 3D Evaluated-Mesh BVH Interface & Assembly Audit -> P0/P1 with exact partName + mm measurements!
    p0_3d_cnt = 0
    for item in (ia.get("defects") or []):
        if not isinstance(item, dict):
            continue
        sev = str(item.get("severity") or "P1").upper()
        if sev == "P0":
            p0_3d_cnt += 1
        d_entry: dict[str, Any] = {
            "zone": str(item.get("zone") or "3D_INTERFACE"),
            "severity": sev,
            "partName": str(item.get("partName") or ""),
            "hostName": str(item.get("hostName") or ""),
            "interfaceType": str(item.get("interfaceType") or ""),
            "measurementMm": item.get("measurementMm"),
            "defect": str(item.get("defect") or ""),
            "geometryFix": str(item.get("geometryFix") or ""),
            "evidenceSource": "3d_bvh_mesh",
        }
        defects.append(d_entry)

    # 1. Layer F Hard Contract Ruler Violations -> P0
    for v in violations:
        vs = str(v)
        z = "SIDE_LEFT" if "front_" in vs else ("SIDE_CENTER" if "mid_" in vs else "SIDE_RIGHT")
        defects.append({
            "zone": z,
            "severity": "P0",
            "defect": f"内部蓝/绿比例标尺硬契约违背：{vs}",
            "geometryFix": "严格按参考侧视图红/蓝/绿标尺重测对应区域上下高度比与斜边角度，确保斜率与比例误差均在契约公差内。",
        })

    # 2. Per-View Silhouette / Oriented-Edge / Layer G Hotspots
    view_to_zone = {"front": "FRONT", "top": "TOP", "iso": "ISO", "side": "SIDE_CENTER"}
    for vk, vinfo in views.items():
        if not isinstance(vinfo, dict):
            continue
        z = view_to_zone.get(vk, vk.upper())
        sil = float(vinfo.get("silhouetteIoU", 0.0))
        edge = float(vinfo.get("interiorEdgeRecall", 0.0))
        env_d = vinfo.get("envelopeDiag") if isinstance(vinfo.get("envelopeDiag"), dict) else {}
        top_g = float(env_d.get("topCrownTooLowPct", 0.0))
        bot_g = float(env_d.get("bottomKeelTooShallowPct", 0.0))
        dark_a = float(env_d.get("excessDarkArtifactPct", 0.0))
        if abs(top_g) >= 6.0 or abs(bot_g) >= 6.0:
            parts = []
            if abs(top_g) >= 6.0:
                parts.append(f"上缘峰顶{'偏低' if top_g > 0 else '偏高'} {abs(top_g):.1f}%")
            if abs(bot_g) >= 6.0:
                parts.append(f"底部龙骨{'偏浅' if bot_g > 0 else '偏深'} {abs(bot_g):.1f}%")
            defects.append({
                "zone": z,
                "severity": "P0" if max(abs(top_g), abs(bot_g)) >= 10.0 else "P1",
                "defect": f"{z} 视图外包络高度/纵深错位：{'，'.join(parts)}（高宽比 {env_d.get('renderHeightOverWidth')} vs 参考 {env_d.get('refHeightOverWidth')}）。",
                "geometryFix": f"按 {z} 视图精准方向误差调整对应截环 Z 坐标（峰顶与底部龙骨分别按百分比拉齐参考外包络）。",
            })
        if dark_a >= 2.2:
            defects.append({
                "zone": z,
                "severity": "P0" if dark_a >= 5.0 else "P1",
                "defect": f"{z} 视图检出 {dark_a:.1f}% 异常深黑块/黑底台阶（原图对应区为亮/中灰金属）。",
                "geometryFix": "移除多余外凸黑底阴影条并检查翻转法线，避免局部黑块遮挡金属曲面。",
            })
        if sil < 82.0:
            defects.append({
                "zone": z,
                "severity": "P0" if sil < 75.0 else "P1",
                "defect": f"{z} 视图外轮廓 IoU 仅 {sil:.1f}%（远低于 99% 门槛），主体比例/纵深与参考图偏差明显。",
                "geometryFix": f"对齐 {z} 视图参考边界框，按视觉外壳与关键截环重调该视图的高度/宽度/深浅包络。",
            })
        elif sil < 95.0:
            defects.append({
                "zone": z,
                "severity": "P1",
                "defect": f"{z} 视图外轮廓 IoU 为 {sil:.1f}%，局部轮廓仍未贴合参考边线。",
                "geometryFix": f"按 {z} 视图 50/50 叠图与红/青轮廓差异区微调突出端头或边缘截环。",
            })
        edge_rec = float(vinfo.get("interiorEdgeRecall", 0.0))
        edge_prec = float(vinfo.get("interiorEdgePrecision", 100.0)) if vinfo.get("interiorEdgePrecision") is not None else 100.0
        edge = float(vinfo.get("edgeScore") if vinfo.get("edgeScore") is not None else edge_rec)
        if edge_rec < 70.0:
            defects.append({
                "zone": z,
                "severity": "P0" if edge_rec < 48.0 else "P1",
                "defect": f"{z} 视图内部定向结构边召回率仅 {edge_rec:.1f}%（精确率 {edge_prec:.1f}%），存在缺失折脊、同心环、分层或折角方向偏差。",
                "geometryFix": f"检查 {z} 视图黄色缺失内部边热区，补齐清晰倒角折面、端盖同心肩台、护板分缝或分层阶梯。",
            })
        elif edge_prec < 62.0:
            defects.append({
                "zone": z,
                "severity": "P1",
                "defect": f"{z} 视图内部结构边精确率仅 {edge_prec:.1f}%（存在大量参考图没有的多余硬拼缝/块状边界）。",
                "geometryFix": f"减少 {z} 视图中独立盒子硬插产生的多余拼接边，改用宿主曲面贴合原语或共边界收口。",
            })
        for hs in (vinfo.get("autoHotspots") or vinfo.get("hotspots") or [])[:3]:
            if not isinstance(hs, dict):
                continue
            reason = str(hs.get("reason") or "")
            sev_val = float(hs.get("severity") or 0.0)
            if sev_val < 28.0:
                continue
            hz = z
            if vk == "side":
                u_val = float(hs.get("u", 0.5))
                hz = "SIDE_LEFT" if u_val < 0.34 else ("SIDE_RIGHT" if u_val > 0.66 else "SIDE_CENTER")
            sp_list = hs.get("sourceParts") if isinstance(hs.get("sourceParts"), list) else []
            sp_tag = ""
            if sp_list:
                sp_tag = " [源零件: " + ", ".join(f"{p.get('part')}({p.get('coveragePct')}%)" for p in sp_list[:2]) + "]"
            h_def: dict[str, Any] = {
                "zone": hz,
                "severity": "P0" if sev_val >= 48.0 else "P1",
                "defect": f"局部热区 ({hs.get('u')}, {hs.get('v')}) 检出 {reason}（严重度 {sev_val:.1f}）{sp_tag}。",
                "geometryFix": (
                    f"直接定位并修正源零件 {', '.join(str(p.get('part')) for p in sp_list[:2])} 的局部 3D 曲率/贴合/倒角参数。"
                    if sp_list
                    else "结合 4x 显微热力图红区重构该处 3D 曲率/凹凸/斜角几何，避免平面块或鼓包吞没细节。"
                ),
            }
            if sp_list:
                h_def["sourceParts"] = sp_list
                h_def["partName"] = str(sp_list[0].get("part") or "")
            if hs.get("boxNorm"):
                h_def["boxNorm"] = hs["boxNorm"]
            defects.append(h_def)

    # 3. Per-Zone 3D Surface-Tilt / Shading-Curvature NCC from 6-Zone Microscope
    zone_nccs: list[float] = []
    for zkey, zval in zones.items():
        if not isinstance(zval, dict):
            continue
        ncc = float(zval.get("shadingNccPct", 0.0))
        zone_nccs.append(ncc)
        if ncc < 78.0:
            norm_z = "SIDE_CENTER" if "CENTER" in zkey else ("SIDE_RIGHT" if "RIGHT" in zkey else ("SIDE_LEFT" if "LEFT" in zkey else zkey.split("_")[0]))
            defects.append({
                "zone": norm_z,
                "severity": "P0" if ncc < 62.0 else "P1",
                "defect": f"{zkey} 3D 表面反射/坡度曲率相关性仅 {ncc:.1f}%，局部凹凸折面或法线朝向与原图不一致。",
                "geometryFix": f"核对显微图 {zkey} 第 4 列红色坡度热力图，修正曲面曲率、钝角/锐角折边或法线平滑组。",
            })

    # Sort P0 ahead of P1/P2 before truncating so critical defects are never evicted!
    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    defects.sort(key=lambda d: sev_rank.get(str(d.get("severity") or "P2"), 2))

    # Compute ruthless deterministic composite score (capped when hard contract violations or P0 defects exist)
    dd_score = float(dd.get("overallScore", 0.0)) if dd else 0.0
    ncc_mean = float(np.mean(zone_nccs)) if zone_nccs else dd_score
    raw_local = (0.62 * dd_score + 0.38 * ncc_mean) if dd else ncc_mean
    p0_cnt = sum(1 for d in defects if d["severity"] == "P0")
    p1_cnt = sum(1 for d in defects if d["severity"] == "P1")
    # Anti-inflation strictness gate (BUGFIX: read edgeScore -> interiorEdgeF1 -> interiorEdgeRecall, NEVER silent 100!)
    pv_all = (dd.get("perView") or {}) if dd else {}
    min_sil = min((float((pv_all.get(k) or {}).get("silhouetteIoU") or 100.0) for k in ("top", "side", "front", "iso") if k in pv_all), default=100.0)
    edge_vals: list[float] = []
    for k in ("top", "side", "front", "iso"):
        if k in pv_all and isinstance(pv_all.get(k), dict):
            ev = pv_all[k].get("edgeScore")
            if ev is None:
                ev = pv_all[k].get("interiorEdgeF1")
            if ev is None:
                ev = pv_all[k].get("interiorEdgeRecall")
            if ev is not None:
                edge_vals.append(float(ev))
    min_edge = min(edge_vals, default=100.0)
    if min_sil < 80.0:
        raw_local = min(raw_local, 70.0)
    if min_edge < 58.0:
        raw_local = min(raw_local, 74.0)
    if p0_3d_cnt > 0:
        # 3D BVH interface P0 (floating part, proud step >18mm, flipped normals) strictly caps score!
        raw_local = min(raw_local, max(25.0, 72.0 - 8.0 * p0_3d_cnt))
    if violations:
        _, pen_units = _compute_monotonic_ruler_penalty(violations)
        raw_local = min(raw_local, max(20.0, 84.0 - 5.0 * pen_units))
    elif p0_cnt > 0:
        raw_local = min(raw_local, 85.0)
    local_score = round(max(0.0, min(100.0, raw_local)), 1)
    verdict = (
        f"纯本地零API确定性裁判打分 {local_score:.1f}/100（不依赖任何云端/GPT账号）："
        f"检出 {p0_cnt} 个 P0（含 {p0_3d_cnt} 个 3D 装配接口缺陷）、{p1_cnt} 个 P1 结构/轮廓/3D曲面坡度缺陷；最差视角轮廓 {min_sil:.1f}% / 内部边 {min_edge:.1f}%。"
        if local_score < 99.0
        else f"纯本地确定性裁判打分 {local_score:.1f}/100，全部轮廓、蓝绿比例标尺、3D装配接口与曲面坡度均达到 99+ 门槛。"
    )
    return {
        "criticScore": local_score,
        "verdict": verdict,
        "worstViewSilhouetteIoU": round(min_sil, 1),
        "worstViewEdgeScore": round(min_edge, 1),
        "interfaceDefectCount": len(ia.get("defects") or []),
        "defects": defects[:24],
    }


def _call_byok_vlm_critic(
    image_paths: list[Path],
    *,
    store: Any = None,
    critic_model: str | None = None,
    timeout_sec: float = 90.0,
) -> tuple[dict[str, Any] | None, str]:
    """Tier 1: Call ANY configured AssetStudio BYOK multimodal/vision API (Gemini / Anthropic / OpenAI-compat / Qwen-VL / GLM-4V / OpenRouter)."""
    import base64
    import json
    import os
    from urllib import request as url_request

    candidates: list[dict[str, str]] = []
    try:
        from . import ai_keys

        st = ai_keys.list_ai_providers(store)
        raw_channels = list(st.get("channels") or [])
        # Prioritize multimodal channels first, then dialogue channels (excluding text-only deepseek-chat if others exist)
        raw_channels.sort(key=lambda c: (0 if c.get("capability") == "multimodal" else 1, 0 if c.get("protocol") in ("gemini", "anthropic") else 1))
        for ch in raw_channels:
            if not ch.get("configured"):
                continue
            proto = str(ch.get("protocol") or "").lower()
            if proto not in ("openai", "anthropic", "gemini", "ollama"):
                continue
            cid = str(ch.get("id") or "")
            key = ai_keys.get_decrypted_key(store, cid) or ""
            if proto != "ollama" and not key:
                continue
            model = str(critic_model or ch.get("model") or ch.get("defaultModel") or "").strip()
            if not model:
                continue
            candidates.append({
                "id": cid,
                "protocol": proto,
                "baseUrl": str(ch.get("baseUrl") or ch.get("defaultBaseUrl") or "").rstrip("/"),
                "model": model,
                "apiKey": key,
            })
    except Exception:
        pass

    # Also honor direct environment API keys (vendor-agnostic: Gemini -> Anthropic -> DashScope/Qwen-VL -> OpenRouter -> OpenAI)
    env_specs = [
        ("env_gemini", "gemini", "https://generativelanguage.googleapis.com", os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "", "gemini-2.5-pro"),
        ("env_anthropic", "anthropic", "https://api.anthropic.com", os.getenv("ANTHROPIC_API_KEY") or "", "claude-sonnet-4-20250514"),
        ("env_dashscope", "openai", "https://dashscope.aliyuncs.com/compatible-mode/v1", os.getenv("DASHSCOPE_API_KEY") or "", "qwen2.5-vl-72b-instruct"),
        ("env_openrouter", "openai", "https://openrouter.ai/api/v1", os.getenv("OPENROUTER_API_KEY") or "", "anthropic/claude-3.7-sonnet"),
        ("env_openai", "openai", os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1", os.getenv("OPENAI_API_KEY") or "", "gpt-4o"),
    ]
    for cid, proto, base_url, api_key, def_model in env_specs:
        if api_key.strip():
            candidates.append({
                "id": cid,
                "protocol": proto,
                "baseUrl": base_url.rstrip("/"),
                "model": critic_model or def_model,
                "apiKey": api_key.strip(),
            })

    if not candidates:
        return None, "no_byok_vision_channel_configured"

    b64_imgs = [base64.b64encode(p.read_bytes()).decode("ascii") for p in image_paths if p.is_file()]
    if not b64_imgs:
        return None, "no_images"

    proxy = _detect_local_http_proxy()
    opener = url_request.build_opener(url_request.ProxyHandler({"http": proxy, "https": proxy})) if proxy else url_request.build_opener()
    last_err = "no_candidate_succeeded"

    for cand in candidates:
        proto = cand["protocol"]
        base_url = cand["baseUrl"]
        model = cand["model"]
        api_key = cand["apiKey"]
        try:
            if proto == "gemini":
                url = f"{base_url}/v1beta/models/{model}:generateContent?key={api_key}"
                parts: list[dict[str, Any]] = [{"text": _CRITIC_PROMPT}]
                for b64 in b64_imgs:
                    parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
                body = json.dumps({"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.1}}).encode("utf-8")
                req = url_request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with opener.open(req, timeout=timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = "".join(
                    str(p.get("text") or "")
                    for p in ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
                )
            elif proto == "anthropic":
                url = f"{base_url}/v1/messages"
                content: list[dict[str, Any]] = [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}
                    for b64 in b64_imgs
                ]
                content.append({"type": "text", "text": _CRITIC_PROMPT})
                body = json.dumps({
                    "model": model,
                    "max_tokens": 1800,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": content}],
                }).encode("utf-8")
                req = url_request.Request(
                    url,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    method="POST",
                )
                with opener.open(req, timeout=timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = "".join(str(b.get("text") or "") for b in (data.get("content") or []) if b.get("type") == "text")
            else:
                # OpenAI-compatible (Qwen-VL, SiliconFlow, GLM-4V, OpenRouter, Ollama /v1, OpenAI)
                url = f"{base_url}/chat/completions"
                content_oai: list[dict[str, Any]] = [{"type": "text", "text": _CRITIC_PROMPT}]
                for b64 in b64_imgs:
                    content_oai.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                body = json.dumps({
                    "model": model,
                    "temperature": 0.1,
                    "max_tokens": 1800,
                    "messages": [{"role": "user", "content": content_oai}],
                }).encode("utf-8")
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                req = url_request.Request(url, data=body, headers=headers, method="POST")
                with opener.open(req, timeout=timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                txt = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "")

            parsed = _extract_json_dict(txt)
            if parsed and "criticScore" in parsed:
                return {
                    "criticMode": f"byok_{proto}",
                    "criticModel": f"{cand['id']}:{model}",
                    "parsed": parsed,
                }, "ok"
            last_err = f"{cand['id']}:unparseable_json"
        except Exception as exc:
            last_err = f"{cand['id']}:{exc}"
    return None, last_err


def _call_ollama_vlm_critic(
    image_paths: list[Path],
    *,
    critic_model: str | None = None,
    timeout_sec: float = 90.0,
) -> tuple[dict[str, Any] | None, str]:
    """Tier 2: Call 100% local, free, offline Ollama Vision model (e.g. qwen2.5vl / llama3.2-vision / minicpm-v / gemma3)."""
    import base64
    import json
    from urllib import request as url_request

    try:
        with url_request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.2) as r:
            tags = json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        return None, f"ollama_not_running:{exc}"

    models = [str(m.get("name") or "") for m in (tags.get("models") or []) if m.get("name")]
    picked = None
    if critic_model and any(critic_model.lower() in m.lower() for m in models):
        picked = next(m for m in models if critic_model.lower() in m.lower())
    else:
        for hint in _OLLAMA_VISION_HINTS:
            for m in models:
                if hint in m.lower():
                    picked = m
                    break
            if picked:
                break
    if not picked:
        return None, f"ollama_no_vision_model_installed(available={len(models)})"

    b64_imgs = [base64.b64encode(p.read_bytes()).decode("ascii") for p in image_paths if p.is_file()]
    body = json.dumps({
        "model": picked,
        "stream": False,
        "format": "json",
        "messages": [{"role": "user", "content": _CRITIC_PROMPT, "images": b64_imgs}],
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    try:
        req = url_request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with url_request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = str((data.get("message") or {}).get("content") or "")
        parsed = _extract_json_dict(txt)
        if parsed and "criticScore" in parsed:
            return {"criticMode": "ollama_local_vlm", "criticModel": picked, "parsed": parsed}, "ok"
        return None, f"ollama_unparseable:{txt[:160]}"
    except Exception as exc:
        return None, f"ollama_call_failed:{exc}"


def _call_claude_cli_critic(
    image_paths: list[Path],
    *,
    critic_model: str | None = None,
    timeout_sec: float = 120.0,
) -> tuple[dict[str, Any] | None, str]:
    """Tier 3: Call local Claude Code CLI in read-only print mode (if installed & authenticated)."""
    import os
    import shutil
    import subprocess

    claude_bin = shutil.which("claude") or shutil.which("claude.exe") or shutil.which("claude.cmd")
    if not claude_bin:
        return None, "claude_cli_not_found"

    img_list = "\n".join(f"- {p.resolve()}" for p in image_paths if p.is_file())
    full_prompt = (
        f"Use the Read tool to inspect these local PNG audit images (do NOT run bash or edit files):\n{img_list}\n\n"
        + _CRITIC_PROMPT
    )
    cmd = [claude_bin, "-p", "--output-format", "text", "--allowedTools", "Read"]
    if critic_model and "claude" in critic_model.lower():
        cmd.extend(["--model", critic_model])

    env = os.environ.copy()
    proxy = _detect_local_http_proxy()
    if proxy:
        env.setdefault("HTTP_PROXY", proxy)
        env.setdefault("HTTPS_PROXY", proxy)

    try:
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout_sec,
            env=env,
        )
        if proc.returncode != 0:
            return None, f"claude_cli_rc{proc.returncode}:{(proc.stderr or proc.stdout or '')[:180]}"
        parsed = _extract_json_dict(proc.stdout or "")
        if parsed and "criticScore" in parsed:
            return {"criticMode": "claude_cli_vlm", "criticModel": critic_model or "claude-code", "parsed": parsed}, "ok"
        return None, f"claude_cli_unparseable:{(proc.stdout or '')[:180]}"
    except Exception as exc:
        return None, f"claude_cli_error:{exc}"


def _call_codex_cli_critic(
    image_paths: list[Path],
    *,
    critic_model: str = "gpt-6.2-astra",
    timeout_sec: float = 120.0,
) -> tuple[dict[str, Any] | None, str]:
    """Tier 4 (Optional): Call local Codex CLI when installed and active (gracefully skipped if expired/unavailable)."""
    import os
    import shutil
    import subprocess
    import tempfile

    codex_bin = shutil.which("codex") or shutil.which("codex.cmd") or shutil.which("codex.ps1")
    if not codex_bin:
        return None, "codex_cli_not_found"

    with tempfile.TemporaryDirectory(prefix="agy_critic_") as td:
        out_file = Path(td) / "critic_out.txt"
        cmd = [
            codex_bin, "exec",
            "-m", critic_model,
            "-s", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-c", 'model_reasoning_effort="low"',
            "-c", "mcp_servers.godot-ai.enabled=false",
            "-c", "mcp_servers.unreal_engine.enabled=false",
            "-c", "mcp_servers.pencil.enabled=false",
            "-c", "mcp_servers.node_repl.enabled=false",
            "-c", "mcp_servers.assetstudio.enabled=false",
        ]
        for p in image_paths:
            if p.is_file():
                cmd.extend(["-i", str(p.resolve())])
        cmd.extend(["-o", str(out_file), "-"])

        env = os.environ.copy()
        proxy = _detect_local_http_proxy()
        if proxy:
            env.setdefault("HTTP_PROXY", proxy)
            env.setdefault("HTTPS_PROXY", proxy)

        full_cmd = (
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", codex_bin, *cmd[1:]]
            if codex_bin.lower().endswith(".ps1")
            else cmd
        )
        try:
            proc = subprocess.run(
                full_cmd,
                input=_CRITIC_PROMPT,
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=timeout_sec,
                env=env,
            )
            raw_txt = out_file.read_text(encoding="utf-8").strip() if out_file.is_file() else (proc.stdout or "").strip()
            parsed = _extract_json_dict(raw_txt)
            if parsed and "criticScore" in parsed:
                return {"criticMode": "codex_vlm", "criticModel": critic_model, "parsed": parsed}, "ok"
            err_tail = (proc.stderr or raw_txt or "")[-220:]
            return None, f"codex_cli_unavailable:{err_tail}"
        except Exception as exc:
            return None, f"codex_cli_error:{exc}"


def run_adversarial_critic_audit(
    microscope_sheet_path: str | Path,
    dual_diff_path: str | Path | None = None,
    *,
    critic_model: str | None = None,
    critic_provider: str = "local_cv",
    store: Any = None,
    dual_diff: dict[str, Any] | None = None,
    microscope: dict[str, Any] | None = None,
    interface_audit: dict[str, Any] | None = None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Run AssetStudio's Zero-LLM Pure-Local Quantitative Critic Audit (default: `critic_provider="local_cv"`).

    By default runs 100% locally in pure math/CV with ZERO LLM/GPT/cloud/Ollama dependency (<0.2s, never expires,
    100% deterministic): combines 4-view Silhouette IoU + Layer B Symmetric Oriented Edges + Layer F Blue/Green Rulers
    + Layer G 3D Surface-Tilt / Curvature NCC + Part-ID Attributed Hotspots + 3D Evaluated-Mesh BVH Interface Audit.
    Optional external VLM providers (`byok`, `ollama`, `claude`, `codex`, `auto`) remain opt-in only.
    """
    images = [p for p in (Path(microscope_sheet_path),) if p.is_file()]
    if dual_diff_path and Path(dual_diff_path).is_file():
        images.append(Path(dual_diff_path))

    local_rep = _build_local_cv_critic_report(dual_diff, microscope, interface_audit=interface_audit)
    local_score = float(local_rep["criticScore"])
    local_p0_defects = [d for d in local_rep["defects"] if d.get("severity") == "P0"]
    dd_passed = bool(dual_diff.get("passed")) if isinstance(dual_diff, dict) else True
    hard_cv_passed = dd_passed and (local_score >= 99.0) and (len(local_p0_defects) == 0)

    prov = (critic_provider or "local_cv").strip().lower() or "local_cv"
    if prov == "auto":
        order = ["byok", "ollama", "claude", "codex"]
    elif prov == "local_cv":
        order = []
    else:
        order = [prov]

    provider_trace: list[dict[str, str]] = []
    vlm_hit: dict[str, Any] | None = None

    for tier in order:
        if not images:
            provider_trace.append({"tier": tier, "status": "no_audit_images"})
            continue
        if tier == "byok":
            hit, msg = _call_byok_vlm_critic(images, store=store, critic_model=critic_model, timeout_sec=min(90.0, timeout_sec))
        elif tier == "ollama":
            hit, msg = _call_ollama_vlm_critic(images, critic_model=critic_model, timeout_sec=min(90.0, timeout_sec))
        elif tier == "claude":
            hit, msg = _call_claude_cli_critic(images, critic_model=critic_model, timeout_sec=timeout_sec)
        elif tier == "codex":
            hit, msg = _call_codex_cli_critic(images, critic_model=critic_model or "gpt-6.2-astra", timeout_sec=timeout_sec)
        else:
            hit, msg = None, f"unknown_provider:{tier}"
        provider_trace.append({"tier": tier, "status": msg[:200]})
        if hit is not None:
            try:
                raw_sc = hit["parsed"].get("criticScore")
                if raw_sc is None:
                    raise ValueError("missing criticScore")
                float(raw_sc)
            except (TypeError, ValueError):
                provider_trace.append({"tier": tier, "status": "invalid_critic_score"})
                continue
            vlm_hit = hit
            break

    if vlm_hit is not None:
        parsed = vlm_hit["parsed"]
        vlm_score = round(max(0.0, min(100.0, float(parsed.get("criticScore", 0.0)))), 1)
        # Dual-gate fusion: VLM cannot inflate score wildly past deterministic CV gate!
        fused_score = round(min(vlm_score, local_score + 12.0), 1) if (dual_diff or microscope) else vlm_score
        # Merge VLM defects + all local CV P0 defects so critical geometry/ruler failures are never lost
        vlm_defects = list(parsed.get("defects") or [])
        return {
            "criticMode": vlm_hit["criticMode"],
            "criticModel": vlm_hit["criticModel"],
            "criticScore": fused_score,
            "vlmRawScore": vlm_score,
            "localCvScore": local_score,
            "passed": (fused_score >= 99.0) and hard_cv_passed,
            "passThreshold": 99.0,
            "verdict": str(parsed.get("verdict") or ""),
            "defects": local_p0_defects + vlm_defects,
            "providerTrace": provider_trace,
        }

    # Tier 5: Deterministic Zero-API Local CV Critic (NEVER fails, NEVER expires!)
    provider_trace.append({"tier": "local_cv", "status": "ok"})
    return {
        "criticMode": "local_cv_critic",
        "criticModel": "AssetStudio-Local-CV-6Zone-Tilt-v1",
        "criticScore": local_score,
        "vlmRawScore": None,
        "localCvScore": local_score,
        "passed": (local_score >= 99.0) and hard_cv_passed,
        "passThreshold": 99.0,
        "verdict": local_rep["verdict"],
        "defects": local_rep["defects"],
        "providerTrace": provider_trace,
    }


def extract_visual_hull_polygons(
    ref_image_path: str,
    *,
    quadrants: dict[str, list[int]] | None = None,
    samples: int = 48,
) -> dict[str, Any]:
    """Extract clean closed 2D silhouette polygons for Top (XY), Side (YZ), and Front (XZ)
    normalized to asset length L=1.0 for a three-view visual hull in Blender.
    """
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)
    n_s = max(16, min(96, int(samples)))

    out: dict[str, Any] = {"refImagePath": str(ref_p), "views": {}}
    # 1. TOP polygon in normalized (x_span, y_len) with y in [-0.5, +0.5]
    top_m = _foreground_mask(quads["top"], is_ref=True)
    tys, txs = np.where(top_m)
    if len(txs) > 20:
        x0, x1, y0, y1 = int(txs.min()), int(txs.max()), int(tys.min()), int(tys.max())
        bw = max(1, x1 - x0)
        cy = 0.5 * (y0 + y1)
        upper_pts, lower_pts = [], []
        for i in range(n_s):
            u = i / (n_s - 1)
            px = int(round(x0 + u * bw))
            col = np.where(top_m[:, px])[0]
            if len(col) >= 2:
                y_norm = u - 0.5
                x_hi = float(cy - col.min()) / bw
                x_lo = float(cy - col.max()) / bw
                upper_pts.append([round(x_hi, 4), round(y_norm, 4)])
                lower_pts.append([round(x_lo, 4), round(y_norm, 4)])
        out["views"]["top"] = {"polyXY": upper_pts + list(reversed(lower_pts)), "wingspanOverLen": round((y1 - y0) / bw, 4)}

    # 2. SIDE polygon in normalized (y_len, z_height) with y in [-0.5, +0.5], z >= 0
    side_m = _foreground_mask(quads["side"], is_ref=True)
    sys_, sxs = np.where(side_m)
    if len(sxs) > 20:
        x0, x1, y0, y1 = int(sxs.min()), int(sxs.max()), int(sys_.min()), int(sys_.max())
        bw = max(1, x1 - x0)
        top_pts, bot_pts = [], []
        for i in range(n_s):
            u = i / (n_s - 1)
            px = int(round(x0 + u * bw))
            col = np.where(side_m[:, px])[0]
            if len(col) >= 2:
                y_norm = u - 0.5
                zt = float(y1 - col.min()) / bw
                zb = float(y1 - col.max()) / bw
                top_pts.append([round(y_norm, 4), round(zt, 4)])
                bot_pts.append([round(y_norm, 4), round(zb, 4)])
        out["views"]["side"] = {"polyYZ": top_pts + list(reversed(bot_pts)), "heightOverLen": round((y1 - y0) / bw, 4)}

    # 3. FRONT polygon in normalized (x_span, z_height) scaled to match Side heightOverLen
    front_m = _foreground_mask(quads["front"], is_ref=True)
    fys, fxs = np.where(front_m)
    if len(fxs) > 20:
        x0, x1, y0, y1 = int(fxs.min()), int(fxs.max()), int(fys.min()), int(fys.max())
        bh = max(1, y1 - y0)
        cx = 0.5 * (x0 + x1)
        h_over_l = float(out["views"].get("side", {}).get("heightOverLen") or 0.38)
        right_pts, left_pts = [], []
        for i in range(n_s):
            v = i / (n_s - 1)
            py = int(round(y1 - v * bh))
            row = np.where(front_m[py, :])[0]
            if len(row) >= 2:
                z_norm = v * h_over_l
                xr = float(row.max() - cx) / bh * h_over_l
                xl = float(row.min() - cx) / bh * h_over_l
                right_pts.append([round(xr, 4), round(z_norm, 4)])
                left_pts.append([round(xl, 4), round(z_norm, 4)])
        out["views"]["front"] = {"polyXZ": right_pts + list(reversed(left_pts)), "widthOverHeight": round((x1 - x0) / bh, 4)}

    return out


def estimate_reference_camera_angles(
    ref_image_path: str,
    *,
    quadrants: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Zero-LLM 3-view Euclidean consistency check & exact projection camera-angle solver.

    - Solves Front elevation pitch θ from exact projected-height equation:
        h * cos(θ) + L_eff * sin(θ) = front_hw_ref * w_over_l
    - Solves Iso camera (azimuth A, elevation E) from Blender's exact screen projection basis:
        tan(α) = cot(A) * sin(E)  =>  A(E) = atan(sin(E) / tan(|α|))
      jointly matching predicted iso H/W against observed iso bbox H/W and preserving port/starboard sign!
    """
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)

    ratios: dict[str, float] = {}
    masks: dict[str, np.ndarray] = {}
    for k in ("top", "side", "front", "iso"):
        m = _foreground_mask(quads[k], is_ref=True)
        masks[k] = m
        ys, xs = np.where(m)
        if len(xs) > 20:
            ratios[k] = float(ys.max() - ys.min()) / max(1.0, float(xs.max() - xs.min()))

    h_over_l = ratios.get("side", 0.38)
    w_over_l = ratios.get("top", 0.64)
    front_hw_ref = ratios.get("front", 0.60)
    theo_ortho_front_hw = h_over_l / max(0.15, w_over_l)

    # Exact front elevation solver: h*cos(el) + l_eff*sin(el) = y_target
    y_target = front_hw_ref * w_over_l
    if front_hw_ref > theo_ortho_front_hw + 0.035 and y_target > h_over_l:
        l_eff = 0.95
        r_amp = math.hypot(h_over_l, l_eff)
        phi = math.atan2(h_over_l, l_eff)
        el_rad = math.asin(min(1.0, y_target / max(1e-6, r_amp))) - phi
        front_el_deg = round(max(0.0, min(20.0, math.degrees(el_rad))), 1)
    else:
        front_el_deg = 0.0

    # Exact Iso (azimuth, elevation) projection solver reusing cached iso mask
    iso_m = masks["iso"]
    iys, ixs = np.where(iso_m)
    iso_az_deg = 42.0
    iso_el_deg = 28.0
    if len(ixs) > 40:
        cx, cy = float(ixs.mean()), float(iys.mean())
        dx = ixs.astype(np.float64) - cx
        dy = -(iys.astype(np.float64) - cy)  # math +Y up
        cov = np.cov(np.vstack([dx, dy]))
        _eigvals, eigvecs = np.linalg.eigh(cov)
        vx, vy = float(eigvecs[0, -1]), float(eigvecs[1, -1])
        if vx < 0:
            vx, vy = -vx, -vy
        signed_tilt_deg = math.degrees(math.atan2(vy, vx))
        abs_tilt_deg = abs(signed_tilt_deg)
        # Only override default 42/28 when iso shows a genuine oblique 3/4 axis tilt (7..55 deg)
        if 7.0 <= abs_tilt_deg <= 55.0:
            tan_a = math.tan(math.radians(abs_tilt_deg))
            iso_hw_obs = ratios.get("iso", 0.66)
            best_err = 1e9
            best_a, best_e = 42.0, 28.0
            for el_c in range(14, 49, 1):
                el_r = math.radians(el_c)
                az_r = math.atan(math.sin(el_r) / max(1e-4, tan_a))
                az_c = math.degrees(az_r)
                if not (20.0 <= az_c <= 70.0):
                    continue
                w_proj = w_over_l * math.cos(az_r) + math.sin(az_r)
                h_proj = (w_over_l * math.sin(az_r) + math.cos(az_r)) * math.sin(el_r) + h_over_l * math.cos(el_r)
                pred_hw = (h_proj / max(1e-4, w_proj)) * 0.98
                err = abs(pred_hw - iso_hw_obs) + 0.0015 * abs(el_c - 30.0)
                if err < best_err:
                    best_err = err
                    best_a, best_e = az_c, float(el_c)
            sign_az = -1.0 if signed_tilt_deg < 0 else 1.0
            iso_az_deg = round(sign_az * best_a, 1)
            iso_el_deg = round(best_e, 1)

    return {
        "sideHeightOverLen": round(h_over_l, 4),
        "topWidthOverLen": round(w_over_l, 4),
        "theoreticalOrthoFrontHW": round(theo_ortho_front_hw, 4),
        "referenceFrontHW": round(front_hw_ref, 4),
        "frontElevationDeg": front_el_deg,
        "isoAzimuthDeg": iso_az_deg,
        "isoElevationDeg": iso_el_deg,
    }


def _dilate_rgba_edge_bleed(rgb: np.ndarray, mask: np.ndarray, iters: int = 16) -> np.ndarray:
    """Pad foreground RGB colors outward across transparent background margins so texture projection
    NEVER samples white studio background on silhouette rims (standard AAA UV margin dilation!)."""
    out = rgb.astype(np.float32).copy()
    valid = mask.copy()
    for _ in range(max(1, iters)):
        if valid.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            # Zero wrap-around borders
            if dy > 0:
                sv[:dy, :] = False
            elif dy < 0:
                sv[dy:, :] = False
            if dx > 0:
                sv[:, :dx] = False
            elif dx < 0:
                sv[:, dx:] = False
            w = sv.astype(np.float32)
            acc += sr * w[:, :, None]
            cnt += w
        fill = (~valid) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid = valid | fill
    return np.clip(out, 0, 255).astype(np.uint8)


def _separable_box_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(H*W) pure-NumPy 2D box blur using float64 separable cumsum with edge padding."""
    r = max(1, int(radius))
    k = 2 * r + 1
    a = arr.astype(np.float64)
    ph = np.pad(a, ((0, 0), (r, r)), mode="edge")
    z0 = np.zeros((a.shape[0], 1), dtype=np.float64)
    cs = np.concatenate([z0, np.cumsum(ph, axis=1, dtype=np.float64)], axis=1)
    h_avg = (cs[:, k:] - cs[:, :-k]) / float(k)
    pv = np.pad(h_avg, ((r, r), (0, 0)), mode="edge")
    z1 = np.zeros((1, a.shape[1]), dtype=np.float64)
    csv = np.concatenate([z1, np.cumsum(pv, axis=0, dtype=np.float64)], axis=0)
    return ((csv[k:, :] - csv[:-k, :]) / float(k)).astype(np.float32)


def _delight_material_aware(rgb: np.ndarray, mask: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """Zero-LLM Material-Aware Intrinsic De-Lighting (Albedo Extraction).

    Removes smooth directional studio shading/falloff from concept art BEFORE Tri-View Texture Projection
    so Cycles & Three.js WebGL relight the 3D geometry ONCE instead of double-lighting!
    Estimate low-frequency illumination within each measured color cluster to preserve local contrast.
    """
    st = max(0.0, min(1.0, float(strength)))
    if st <= 1e-3 or not mask.any():
        return rgb.copy()
    arr = rgb.astype(np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    h, w = lum.shape
    blur_r = max(10, min(32, min(h, w) // 9))

    zones, _ = _segment_universal_zones(arr, mask)
    gain = np.ones((h, w), dtype=np.float32)
    for m_sub in zones.values():
        cnt = int(m_sub.sum())
        if cnt < 48 or st <= 1e-3:
            continue
        mf = m_sub.astype(np.float32)
        num = _separable_box_blur(lum * mf, blur_r)
        den = np.maximum(1e-6, _separable_box_blur(mf, blur_r))
        l_smooth = num / den
        l_target = float(np.median(lum[m_sub]))
        ratio = np.clip(l_target / np.maximum(24.0, l_smooth), 0.65, 1.55)
        g_sub = np.clip(ratio ** st, 0.72, 1.42)
        gain[m_sub] = g_sub[m_sub]

    # Mask-normalized smoothing across material seams (radius=2): background gain=1.0 NEVER leaks inward!
    mf_all = mask.astype(np.float32)
    gain_s = _separable_box_blur(gain * mf_all, 2) / np.maximum(1e-6, _separable_box_blur(mf_all, 2))
    out = arr.copy()
    out[mask] = np.clip(arr[mask] * gain_s[mask, None], 0.0, 255.0)
    return out.astype(np.uint8)


def estimate_reference_lighting(
    ref_image_path: str,
    *,
    quadrants: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Upgrade 5A (100% Zero-LLM): Inverse Studio Lighting Estimator from 4-view reference concept art.

    Measures directional luminance gradients & shading dynamic range across neutral metallic surfaces in
    TOP, SIDE, and FRONT views to automatically match Blender Cycles' studio Key/Fill/Rim rig (azimuth,
    elevation, softbox size, key-to-fill contrast, and neutral environment tint) to the reference art!
    """
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)

    def _neutral_metal_stats(im: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.array(im, dtype=np.float32)
        m = _foreground_mask(im, is_ref=True)
        zones, _ = _segment_universal_zones(arr, m)
        m_met = zones["neutralBase"]
        if int(m_met.sum()) < 40:
            m_met = m
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        return arr, lum, m_met

    def _split_bias(lum: np.ndarray, m: np.ndarray, axis: int) -> float:
        ys, xs = np.where(m)
        if xs.size < 40:
            return 0.0
        coords = xs if axis == 1 else ys
        mid = float(np.median(coords))
        hi = m & ((np.arange(m.shape[axis])[None, :] if axis == 1 else np.arange(m.shape[axis])[:, None]) > mid)
        lo = m & (~hi)
        if int(hi.sum()) < 15 or int(lo.sum()) < 15:
            return 0.0
        l_hi = float(np.median(lum[hi]))
        l_lo = float(np.median(lum[lo]))
        return float(np.clip((l_hi - l_lo) / max(25.0, 0.5 * (l_hi + l_lo)), -0.6, 0.6))

    s_arr, s_lum, s_m = _neutral_metal_stats(quads["side"])
    f_arr, f_lum, f_m = _neutral_metal_stats(quads["front"])
    t_arr, t_lum, t_m = _neutral_metal_stats(quads["top"])

    # World X bias (+X = right in FRONT view, lower rows in TOP view since Blender TOP cam has rotZ=+90 deg!)
    bx_front = _split_bias(f_lum, f_m, axis=1)
    bx_top = _split_bias(t_lum, t_m, axis=0)
    dir_x = float(np.clip(0.65 * bx_front + 0.35 * bx_top, -0.5, 0.5))

    # World Y bias (+Y = right in SIDE and TOP views, -Y = left)
    by_side = _split_bias(s_lum, s_m, axis=1)
    by_top = _split_bias(t_lum, t_m, axis=1)
    dir_y = float(np.clip(0.60 * by_side + 0.40 * by_top, -0.5, 0.5))

    # World Z bias (+Z = top/upper rows in SIDE & FRONT views -> smaller y index!)
    bz_side = -_split_bias(s_lum, s_m, axis=0)
    bz_front = -_split_bias(f_lum, f_m, axis=0)
    dir_z = float(np.clip(0.55 * bz_side + 0.45 * bz_front, -0.2, 0.65))

    # Shading contrast across SIDE + FRONT neutral metal
    c_vals = []
    for lum, m in ((s_lum, s_m), (f_lum, f_m)):
        if int(m.sum()) >= 40:
            v = lum[m]
            p18, p50, p88 = np.percentile(v, [18, 50, 88])
            c_vals.append(float((p88 - p18) / max(28.0, p50)))
    contrast = float(np.mean(c_vals)) if c_vals else 0.52
    contrast = float(np.clip(contrast, 0.18, 1.15))

    # Map contrast & directional bias to physically well-behaved Cycles studio rig parameters
    # Keep front-hemisphere denominator positive so azimuth never flips 170 deg discontinuously when stern is brighter!
    key_az_deg = round(float(np.clip(math.degrees(math.atan2(dir_x, max(0.12, 0.25 - dir_y))), -110.0, 110.0)), 1)
    key_el_deg = round(float(np.clip(36.0 + 48.0 * dir_z, 26.0, 68.0)), 1)

    # Higher contrast -> moderately stronger key-to-fill ratio & tighter softbox, kept within balanced
    # studio bounds so flat horizontal decks never wash out with overhead specular glare and flanks stay well-lit!
    t_c = float(np.clip((contrast - 0.25) / 0.65, 0.0, 1.0))
    world_strength = round(0.96 - 0.20 * t_c, 3)     # 0.96 (soft) -> 0.76 (crisp)
    key_energy = round(245.0 + 55.0 * t_c, 1)        # 245 -> 300
    fill_energy = round(260.0 - 30.0 * t_c, 1)       # 260 -> 230
    rim_energy = round(235.0 + 35.0 * t_c, 1)        # 235 -> 270
    key_size = round(6.2 - 1.1 * t_c, 2)             # 6.2 -> 5.1

    # Estimate subtle neutral studio environment tint (clamped to ±7% so albedos never skew)
    tint = [1.0, 1.0, 1.0]
    if int(s_m.sum()) >= 40:
        sl = s_lum[s_m]
        p35, p85 = np.percentile(sl, [35, 85])
        mid_m = s_m & (s_lum >= p35) & (s_lum <= p85)
        if int(mid_m.sum()) >= 30:
            rgb_med = np.median(s_arr[mid_m], axis=0)
            m_avg = max(1e-3, float(rgb_med.mean()))
            tint = [round(float(np.clip(c / m_avg, 0.93, 1.07)), 4) for c in rgb_med]

    return {
        "keyAzimuthDeg": key_az_deg,
        "keyElevationDeg": key_el_deg,
        "shadingContrast": round(contrast, 3),
        "worldStrength": world_strength,
        "keyEnergy": key_energy,
        "fillEnergy": fill_energy,
        "rimEnergy": rim_energy,
        "keySize": key_size,
        "worldTintRGB": tint,
        "dirBiasXYZ": [round(dir_x, 3), round(dir_y, 3), round(dir_z, 3)],
    }


def prepare_triview_projection_maps(
    ref_image_path: str,
    out_dir: str | Path,
    *,
    quadrants: dict[str, list[int]] | None = None,
    bleed_iters: int = 18,
    blend_strength: float = 0.88,
    delight_strength: float = 0.45,
    include_iso: bool = False,
) -> dict[str, Any]:
    """Extract tight-cropped, material-aware de-lit, margin-dilated RGBA projection textures for TOP, SIDE,
    FRONT (and optionally ISO) views so Blender can perform 100% local, zero-LLM Normal-Weighted Multi-View
    Texture Projection directly onto any hard-surface 3D mesh without white/black halos or double-lighting!"""
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    dl_st = max(0.0, min(1.0, float(delight_strength)))
    keys = ("top", "side", "front", "iso") if include_iso else ("top", "side", "front")
    maps: dict[str, str] = {}
    for key in keys:
        qim = quads[key]
        mask = _foreground_mask(qim, is_ref=True)
        ys, xs = np.where(mask)
        if len(xs) < 20:
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        crop_rgb = np.array(qim.crop((x0, y0, x1, y1)), dtype=np.uint8)
        crop_m = mask[y0:y1, x0:x1]
        # Soft-eroded alpha (1px interior guard) keeps projected texture strictly inside silhouette
        # AND de-lighting + bleeding from inner_m prevents 1px anti-aliased white studio rim from biasing metal or bleeding!
        inner_m = _erode_mask(crop_m, radius=1)
        bleed_src = inner_m if inner_m.any() else crop_m
        # Upgrade 2: Material-Aware Intrinsic De-Lighting removes directional concept shading before Cycles relights!
        if dl_st > 1e-3:
            crop_rgb = _delight_material_aware(crop_rgb, bleed_src, strength=dl_st)
        bleed_rgb = _dilate_rgba_edge_bleed(crop_rgb, bleed_src, iters=bleed_iters)
        alpha = np.where(inner_m, 255, np.where(crop_m, 180, 0)).astype(np.uint8)
        # CRITICAL: Resize RGB and Alpha SEPARATELY! Pillow's RGBA resize premultiplies by alpha,
        # which would wipe the entire alpha==0 edge-bleed margin to black (0,0,0,0)!
        h, w = crop_rgb.shape[:2]
        tw, th = max(256, w * 2), max(256, h * 2)
        rgb_rz = Image.fromarray(bleed_rgb, mode="RGB").resize((tw, th), Image.LANCZOS)
        a_rz = Image.fromarray(alpha, mode="L").resize((tw, th), Image.BILINEAR)
        out_im = Image.merge("RGBA", (*rgb_rz.split(), a_rz))
        fp = od / f"triview_proj_{key}.png"
        out_im.save(fp, compress_level=1)
        maps[key] = str(fp)

    return {
        "refImagePath": str(ref_p),
        "maps": maps,
        "blendStrength": float(max(0.0, min(1.0, blend_strength))),
        "delightStrength": dl_st,
    }


def extract_semantic_anchors(
    ref_image_path: str,
    *,
    asset_len: float | None = None,
    ship_len: float | None = None,
    y_origin: float | None = None,
    y_prow: float | None = None,
    z_origin: float = 0.0,
    quadrants: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """100% Zero-LLM, Asset-Agnostic Semantic Anchor & World-Space Envelope Extractor.

    Extracts universal geometric & chromatic landmarks from any 4-view orthographic blueprint:
      - `envelopeMeters`: `topHalfWidthM`, `sideZTopM`, `sideZBotM`, `frontHalfWidthByZM`
      - `chromaticZones`: SIDE auto-discovered chromatic accent clusters + Layer-F ruler targets
      - `topPrimaryZone`: bounds of the largest measured TOP color region
    """
    resolved_len = float(asset_len if asset_len is not None else (ship_len if ship_len is not None else 1.0))
    resolved_y0 = float(y_origin if y_origin is not None else (y_prow if y_prow is not None else -0.5 * resolved_len))
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)

    def u2y(u: float) -> float:
        return round(resolved_y0 + u * resolved_len, 4)

    def zl2z(zl: float) -> float:
        return round(z_origin + zl * resolved_len, 4)

    out: dict[str, Any] = {
        "coordinateFrame": {"assetLen": resolved_len, "yOrigin": resolved_y0, "zOrigin": z_origin},
        "envelopeMeters": {},
        "chromaticZones": [],
        "topPrimaryZone": {},
    }

    # --- SIDE VIEW LANDMARKS ---
    sim = quads["side"]
    sm = _foreground_mask(sim, is_ref=True)
    sarr = np.array(sim, dtype=np.float32)
    sys_, sxs = np.where(sm)
    side_h_over_l = None
    if len(sxs) > 40:
        x0, x1, y0, y1 = int(sxs.min()), int(sxs.max()), int(sys_.min()), int(sys_.max())
        L = max(1.0, float(x1 - x0))
        H_px = max(1.0, float(y1 - y0))
        side_h_over_l = H_px / L

        # 1. Envelope Z curves in meters (guaranteed 25 stations)
        z_top_m, z_bot_m = [], []
        last_zt, last_zb = zl2z(0.5 * side_h_over_l), zl2z(0.0)
        for i in range(25):
            u = i / 24.0
            px = max(0, min(sm.shape[1] - 1, int(round(x0 + u * L))))
            col = np.where(sm[:, px])[0]
            if len(col) >= 1:
                last_zt = zl2z((y1 - int(col.min())) / L)
                last_zb = zl2z((y1 - int(col.max())) / L)
            z_top_m.append([round(u, 3), u2y(u), last_zt])
            z_bot_m.append([round(u, 3), u2y(u), last_zb])
        out["envelopeMeters"]["sideZTopM"] = z_top_m
        out["envelopeMeters"]["sideZBotM"] = z_bot_m

        rulers = _extract_side_internal_rulers(sarr, sm)
        for r in rulers:
            ur = r["uRange"]
            out["chromaticZones"].append({
                "id": r["id"],
                "zone": r.get("zone"),
                "uRange": ur,
                "yRangeM": [u2y(ur[0]), u2y(ur[1])],
                "zRangeM": [zl2z(r["zoneBotZOverLen"]), zl2z(r["zoneTopZOverLen"])],
                "upperToLowerRatio": r["upperToLowerRatio"],
                "leadingEdgeSlantDeg": r["leadingEdgeSlantDeg"],
                "lowerSeamSlantDeg": r["lowerSeamSlantDeg"],
            })

    # --- TOP VIEW LANDMARKS ---
    tim = quads["top"]
    tm = _foreground_mask(tim, is_ref=True)
    tarr = np.array(tim, dtype=np.float32)
    tys, txs = np.where(tm)
    if len(txs) > 40:
        tx0, tx1, ty0, ty1 = int(txs.min()), int(txs.max()), int(tys.min()), int(tys.max())
        tL = max(1.0, float(tx1 - tx0))

        hw_m = []
        last_hw = 0.0
        for i in range(25):
            u = i / 24.0
            px = max(0, min(tm.shape[1] - 1, int(round(tx0 + u * tL))))
            col = np.where(tm[:, px])[0]
            if len(col) >= 1:
                last_hw = round(0.5 * float(col.max() - col.min()) / tL * resolved_len, 4)
            hw_m.append([round(u, 3), u2y(u), last_hw])
        out["envelopeMeters"]["topHalfWidthM"] = hw_m

        # Report measured bounds without inferring a structure from its color.
        tzones, tprotos = _segment_universal_zones(tarr, tm)
        if tprotos:
            top_zname = str(tprotos[0]["name"])
            wm = tzones[top_zname]
            wys, wxs = np.where(wm)
            if len(wxs) > 40:
                wu0, wu1 = float((wxs.min() - tx0) / tL), float((wxs.max() - tx0) / tL)
                whw = 0.5 * float(wys.max() - wys.min()) / tL * resolved_len
                top_z_info: dict[str, Any] = {
                    "zoneName": top_zname,
                    "uRange": [round(wu0, 3), round(wu1, 3)],
                    "yStartM": u2y(wu0),
                    "yEndM": u2y(wu1),
                    "maxHalfWidthM": round(whw, 4),
                }
                out["topPrimaryZone"] = top_z_info

    # --- FRONT VIEW ENVELOPE (`frontHalfWidthByZM`) ---
    fim = quads["front"]
    fm = _foreground_mask(fim, is_ref=True)
    fys, fxs = np.where(fm)
    if len(fxs) > 40 and side_h_over_l is not None:
        fy0, fy1 = int(fys.min()), int(fys.max())
        fbh = max(1.0, float(fy1 - fy0))
        front_hw_z = []
        last_fhw = 0.0
        for i in range(25):
            v = i / 24.0
            py = max(0, min(fm.shape[0] - 1, int(round(fy1 - v * fbh))))
            row = np.where(fm[py, :])[0]
            if len(row) >= 1:
                last_fhw = round(0.5 * float(row.max() - row.min()) / fbh * side_h_over_l * resolved_len, 4)
            front_hw_z.append([round(v, 3), zl2z(v * side_h_over_l), last_fhw])
        out["envelopeMeters"]["frontHalfWidthByZM"] = front_hw_z

    return out


def extract_silhouette_envelope_curves(
    ref_image_path: str,
    *,
    quadrants: dict[str, list[int]] | None = None,
    samples: int = 64,
) -> dict[str, Any]:
    """Upgrade 1 (100% Zero-LLM): Extract dense, smooth, normalized 3-view orthographic silhouette envelope curves
    so Blender's Silhouette-Locked Smooth FFD Deformation can conform primary structural meshes directly to the
    exact TOP, SIDE, and FRONT reference pixel silhouettes (breaking the ~91% hand-spline ceiling)!"""
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)
    n_s = max(16, min(128, int(samples)))

    out: dict[str, Any] = {"samples": n_s, "top": {}, "side": {}, "front": {}}

    # 1. TOP half-width envelope normalized by TOP length L_top: [u, halfWidthOverLen]
    tm = _foreground_mask(quads["top"], is_ref=True)
    tys, txs = np.where(tm)
    if len(txs) > 40:
        x0, x1, y0, y1 = int(txs.min()), int(txs.max()), int(tys.min()), int(tys.max())
        tL = max(1.0, float(x1 - x0))
        hw_list = []
        last_hw = 0.0
        for i in range(n_s):
            u = i / (n_s - 1)
            px = max(0, min(tm.shape[1] - 1, int(round(x0 + u * tL))))
            col = np.where(tm[:, px])[0]
            if len(col) >= 1:
                last_hw = 0.5 * float(col.max() - col.min()) / tL
            hw_list.append([round(u, 4), round(last_hw, 5)])
        out["top"] = {"detected": True, "aspect": round(float(y1 - y0) / tL, 4), "halfWidthByU": hw_list}

    # 2. SIDE top & bottom envelope normalized by SIDE length L_side: [u, zTopOverLen, zBotOverLen]
    sm = _foreground_mask(quads["side"], is_ref=True)
    sys_, sxs = np.where(sm)
    if len(sxs) > 40:
        x0, x1, y0, y1 = int(sxs.min()), int(sxs.max()), int(sys_.min()), int(sys_.max())
        sL = max(1.0, float(x1 - x0))
        zt_list, zb_list = [], []
        last_zt, last_zb = 0.5 * float(y1 - y0) / sL, 0.0
        for i in range(n_s):
            u = i / (n_s - 1)
            px = max(0, min(sm.shape[1] - 1, int(round(x0 + u * sL))))
            col = np.where(sm[:, px])[0]
            if len(col) >= 1:
                last_zt = float(y1 - int(col.min())) / sL
                last_zb = float(y1 - int(col.max())) / sL
            zt_list.append([round(u, 4), round(last_zt, 5)])
            zb_list.append([round(u, 4), round(last_zb, 5)])
        out["side"] = {"detected": True, "aspect": round(float(y1 - y0) / sL, 4), "zTopByU": zt_list, "zBotByU": zb_list}

    # 3. FRONT half-width by normalized height v in [0, 1] (0=bottom, 1=top): [v, halfWidthOverHeight]
    fm = _foreground_mask(quads["front"], is_ref=True)
    fys, fxs = np.where(fm)
    if len(fxs) > 40:
        x0, x1, y0, y1 = int(fxs.min()), int(fxs.max()), int(fys.min()), int(fys.max())
        fH = max(1.0, float(y1 - y0))
        fW = max(1.0, float(x1 - x0))
        fhw_list = []
        last_fhw = 0.0
        for i in range(n_s):
            v = i / (n_s - 1)
            py = max(0, min(fm.shape[0] - 1, int(round(y1 - v * fH))))
            row = np.where(fm[py, :])[0]
            if len(row) >= 1:
                last_fhw = 0.5 * float(row.max() - row.min()) / fH
            fhw_list.append([round(v, 4), round(last_fhw, 5)])
        out["front"] = {"detected": True, "aspect": round(fH / fW, 4), "halfWidthByV": fhw_list}

    return out


def build_autofit_ref_bundle(
    ref_image_path: str,
    out_npz_path: str | Path,
    *,
    quadrants: dict[str, list[int]] | None = None,
    size: int = 256,
) -> dict[str, Any]:
    """Step 2+3 Product Upgrade: Pre-compute a compact pure-NumPy reference bundle (.npz + JSON metadata)
    so Blender's in-process Auto-Fit Optimizer AND ISO Camera Auto-Solver can evaluate 3-view Silhouette IoU,
    Semantic Zone IoU, Interior Edge F1, Layer F Blue/Green Rulers, AND ISO Camera Alignment in <15ms!"""
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)
    cam_angles = estimate_reference_camera_angles(str(ref_p), quadrants=quadrants)

    sz = max(128, min(384, int(size)))
    arrays: dict[str, np.ndarray] = {}
    detected: dict[str, bool] = {}
    side_rulers: list[dict[str, Any]] = []
    chromatic_prototypes: dict[str, list[dict[str, Any]]] = {}
    for k in ("top", "side", "front", "iso"):
        r_can, r_mask, _ = _tight_crop_fit(quads[k], size=sz, is_ref=True, pad=max(8, sz // 20))
        detected[k] = bool(int(r_mask.sum()) > 32)
        arrays[f"mask_{k}"] = r_mask.astype(np.uint8)
        if k == "iso":
            continue
        r_arr = np.array(r_can, dtype=np.float32)
        r_gray = 0.299 * r_arr[:, :, 0] + 0.587 * r_arr[:, :, 1] + 0.114 * r_arr[:, :, 2]
        _, _, rmag = _sobel_xy(r_gray)
        inner = _erode_mask(r_mask, radius=3)
        r_edges_raw = (rmag > 0.25) & inner
        r_edges = _dilate_mask(r_edges_raw, radius=2)
        zones, protos = _segment_universal_zones(r_arr, r_mask)
        chromatic_prototypes[k] = protos
        arrays[f"edge_{k}"] = r_edges.astype(np.uint8)
        arrays[f"edge_raw_{k}"] = r_edges_raw.astype(np.uint8)
        z_empty = np.zeros((sz, sz), dtype=np.uint8)
        arrays[f"accent0_{k}"] = zones[str(protos[0]["name"])].astype(np.uint8) if len(protos) >= 1 else z_empty
        arrays[f"accent1_{k}"] = zones[str(protos[1]["name"])].astype(np.uint8) if len(protos) >= 2 else z_empty
        arrays[f"dark_{k}"] = zones["darkNeutral"].astype(np.uint8)
        if k == "side":
            side_rulers = _extract_side_internal_rulers(r_arr, r_mask, prototypes=protos)

    npz_p = Path(out_npz_path)
    npz_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_p, **arrays)
    return {
        "bundleNpzPath": str(npz_p),
        "size": sz,
        "detected": detected,
        "cameraAngles": cam_angles,
        "chromaticPrototypes": chromatic_prototypes,
        "sideRulers": side_rulers,
    }


def rectify_4view_blueprint(
    ref_image_path: str,
    out_rectified_path: str | Path,
    *,
    quadrants: dict[str, list[int]] | None = None,
    enforce_symmetry: bool = False,
    normalize_lighting: bool = True,
    align_aspects: bool = True,
    samples: int = 41,
    asset_len: float | None = None,
    ship_len: float | None = None,
    tile_size: int = 768,
) -> dict[str, Any]:
    """Zero-LLM, Asset-Agnostic 4-View Blueprint Cross-View Rectifier & Canonical Envelope Extractor."""
    resolved_len = float(asset_len if asset_len is not None else (ship_len if ship_len is not None else 1.0))
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Blueprint image not found: {ref_p}")
    ref_im = _open_rgb(ref_p)
    quads = _split_4view_quadrants(ref_im, quadrants=quadrants)
    bg_rgb = np.array([245.0, 246.0, 250.0], dtype=np.float32)

    def _measure_quads(q_map: dict[str, Image.Image]) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
        crops: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        dims: dict[str, tuple[int, int]] = {}
        lums: dict[str, float] = {}
        sym: dict[str, float] = {}
        for k in ("iso", "top", "front", "side"):
            im_k = q_map[k].convert("RGB")
            m_k = _foreground_mask(im_k, is_ref=True)
            ys, xs = np.where(m_k)
            if len(xs) < 24:
                arr_k = np.array(im_k, dtype=np.uint8)
                crops[k] = (arr_k, m_k)
                dims[k] = (max(1, im_k.width), max(1, im_k.height))
                lums[k] = 128.0
                continue
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            sub_arr = np.array(im_k.crop((x0, y0, x1 + 1, y1 + 1)), dtype=np.uint8)
            sub_m = m_k[y0 : y1 + 1, x0 : x1 + 1].copy()
            crops[k] = (sub_arr, sub_m)
            bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
            dims[k] = (bw, bh)
            pts = sub_arr[sub_m].astype(np.float32)
            lums[k] = float(np.median(0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]))
            if k == "top":
                mf = sub_m[::-1, :]
                sym["top"] = round(float((sub_m & mf).sum()) / max(1.0, float((sub_m | mf).sum())), 4)
            elif k == "front":
                mf = sub_m[:, ::-1]
                sym["front"] = round(float((sub_m & mf).sum()) / max(1.0, float((sub_m | mf).sum())), 4)

        w_top_over_l = dims["top"][1] / max(1.0, float(dims["top"][0]))
        h_side_over_l = dims["side"][1] / max(1.0, float(dims["side"][0]))
        front_w_over_h = dims["front"][0] / max(1.0, float(dims["front"][1]))
        theo_front_w_over_h = w_top_over_l / max(1e-4, h_side_over_l)
        aspect_err_pct = abs(front_w_over_h - theo_front_w_over_h) / max(1e-4, theo_front_w_over_h) * 100.0
        lum_vals = [lums[k] for k in ("top", "side", "front", "iso") if k in lums]
        diag = {
            "topWidthOverLen": round(w_top_over_l, 4),
            "sideHeightOverLen": round(h_side_over_l, 4),
            "frontWidthOverHeight": round(front_w_over_h, 4),
            "theoreticalFrontWidthOverHeight": round(theo_front_w_over_h, 4),
            "crossViewAspectErrorPct": round(aspect_err_pct, 2),
            "topSymmetryIoU": sym.get("top", 0.0),
            "frontSymmetryIoU": sym.get("front", 0.0),
            "viewMedianLuminance": {k: round(v, 2) for k, v in lums.items()},
            "luminanceSpread": round((max(lum_vals) - min(lum_vals)) if lum_vals else 0.0, 2),
        }
        return diag, crops

    raw_diag, crops = _measure_quads(quads)
    # Pitch-aware 3D orthographic Front height projection: if FRONT was drawn with a gentle camera pitch `el_f`
    # (e.g. 6 deg looking slightly down onto the deck), true projected front height = H_side*cos(el) + L*sin(el)!
    cam_est_raw = estimate_reference_camera_angles(str(ref_p), quadrants=quadrants)
    front_el_deg = max(0.0, min(18.0, float((cam_est_raw or {}).get("frontElevationDeg") or 0.0)))
    el_rad = math.radians(front_el_deg)
    proj_h_over_l = float(raw_diag["sideHeightOverLen"]) * math.cos(el_rad) + 1.0 * math.sin(el_rad)
    pitch_aware_theo_ar = float(raw_diag["topWidthOverLen"]) / max(1e-4, proj_h_over_l)
    raw_front_ar = float(raw_diag["frontWidthOverHeight"])
    pitch_aware_err_pct = abs(raw_front_ar - pitch_aware_theo_ar) / max(1e-4, pitch_aware_theo_ar) * 100.0
    raw_diag["frontElevationDeg"] = round(front_el_deg, 2)
    raw_diag["pitchAwareFrontWidthOverHeight"] = round(pitch_aware_theo_ar, 4)
    raw_diag["pitchAwareAspectErrorPct"] = round(pitch_aware_err_pct, 2)
    global_med_lum = float(np.median(list(raw_diag["viewMedianLuminance"].values()))) if raw_diag["viewMedianLuminance"] else 135.0

    actions_applied: list[str] = []
    rect_tiles: dict[str, Image.Image] = {}
    t_sz = max(384, min(1024, int(tile_size)))
    pad_px = max(24, t_sz // 16)

    for k in ("iso", "top", "front", "side"):
        sub_arr, sub_m = crops[k]
        arr_f = sub_arr.astype(np.float32)

        # 1. Cross-view lighting & white-balance equalization (foreground only!)
        if normalize_lighting and int(sub_m.sum()) > 32:
            v_lum = float(raw_diag["viewMedianLuminance"].get(k, global_med_lum))
            if v_lum > 15.0:
                gain = max(0.88, min(1.15, (global_med_lum / v_lum) ** 0.72))
                if abs(gain - 1.0) > 0.015:
                    arr_f[sub_m] = np.clip(arr_f[sub_m] * gain, 0.0, 255.0)
                    actions_applied.append(f"{k}:lum_gain={gain:.3f}")

        # Clean crisp background outside foreground mask (preserving 2px anti-aliased edge transition)
        aa_ring = _dilate_mask(sub_m, radius=2) & (~sub_m)
        bg_mask = (~sub_m) & (~aa_ring)
        arr_f[bg_mask] = bg_rgb

        # 2. Rim-only bilateral symmetry harmonization on TOP (vertical) & FRONT (horizontal)
        #    Symmetrizes outer silhouette contour & missing rim pixels WITHOUT blurring crisp interior planks/rivets!
        if enforce_symmetry and k == "top" and float(raw_diag.get("topSymmetryIoU", 0.0)) >= 0.82:
            arr_flip = arr_f[::-1, :, :]
            m_flip = sub_m[::-1, :]
            only_f = (~sub_m) & m_flip
            sym_arr = arr_f.copy()
            sym_arr[only_f] = arr_flip[only_f]
            arr_f = sym_arr
            sub_m = sub_m | m_flip
            actions_applied.append(f"top:rim_sym(raw={raw_diag['topSymmetryIoU']:.3f})")
        elif enforce_symmetry and k == "front" and float(raw_diag.get("frontSymmetryIoU", 0.0)) >= 0.82:
            arr_flip = arr_f[:, ::-1, :]
            m_flip = sub_m[:, ::-1]
            only_f = (~sub_m) & m_flip
            sym_arr = arr_f.copy()
            sym_arr[only_f] = arr_flip[only_f]
            arr_f = sym_arr
            sub_m = sub_m | m_flip
            actions_applied.append(f"front:rim_sym(raw={raw_diag['frontSymmetryIoU']:.3f})")

        tile_im = Image.fromarray(np.clip(arr_f, 0, 255).astype(np.uint8), mode="RGB")

        # 3. Cross-view orthographic aspect reconciliation on FRONT toward theoretical W_top/H_side!
        #    When FRONT is taller than theoretical ortho (possible gentle camera pitch), reconcile gently (half-damped
        #    up to +/-12%); when FRONT is wider than theoretical or contradiction >18%, reconcile strongly (up to +/-18%)!
        if align_aspects and k == "front":
            raw_ar = float(raw_diag["frontWidthOverHeight"])
            theo_ar = float(raw_diag["theoreticalFrontWidthOverHeight"])
            err_check = float(raw_diag["crossViewAspectErrorPct"])
            if raw_ar > 0.1 and theo_ar > 0.1 and err_check > 2.5:
                full_ratio = theo_ar / raw_ar
                # Gentle 0.65 damping when front is slightly taller (preserves modest pitch), full when contradiction is large!
                damp = 0.65 if (full_ratio > 1.0 and err_check < 18.0) else 1.0
                ratio = max(0.84, min(1.18, full_ratio ** damp))
                new_w = max(16, int(round(tile_im.width * math.sqrt(ratio))))
                new_h = max(16, int(round(tile_im.height / math.sqrt(ratio))))
                tile_im = tile_im.resize((new_w, new_h), Image.LANCZOS)
                actions_applied.append(f"front:aspect_reconcile(x{ratio:.3f},el={front_el_deg:.1f}deg)")

        # Fit centered cleanly inside uniform t_sz x t_sz tile
        sw, sh = tile_im.size
        sc = (t_sz - 2 * pad_px) / max(1, max(sw, sh))
        nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
        r_im = tile_im.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGB", (t_sz, t_sz), (245, 246, 250))
        canvas.paste(r_im, ((t_sz - nw) // 2, (t_sz - nh) // 2))
        rect_tiles[k] = canvas

    # Compose standard 2x2 sheet (TL=ISO, TR=TOP, BL=FRONT, BR=SIDE)
    sheet = Image.new("RGB", (t_sz * 2, t_sz * 2), (245, 246, 250))
    sheet.paste(rect_tiles["iso"], (0, 0))
    sheet.paste(rect_tiles["top"], (t_sz, 0))
    sheet.paste(rect_tiles["front"], (0, t_sz))
    sheet.paste(rect_tiles["side"], (t_sz, t_sz))

    out_p = Path(out_rectified_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_p, compress_level=1)

    after_diag, rect_crops = _measure_quads(rect_tiles)

    # 4. Extract Clean Canonical World-Meter Body Curves directly from Rectified Views!
    n_s = max(17, min(65, int(samples)))
    us = np.linspace(0.0, 1.0, n_s, dtype=np.float64)
    L_m = resolved_len
    y0_m = -0.5 * L_m

    # TOP curves (totalHalfWidthM + primary interior chromatic zone curve)
    t_arr, t_m = rect_crops["top"]
    tbw = max(1, t_m.shape[1])
    total_hw = np.zeros(n_s, dtype=np.float64)
    for i, u in enumerate(us):
        px = min(tbw - 1, max(0, int(round(float(u) * (tbw - 1)))))
        col = np.where(t_m[:, px])[0]
        total_hw[i] = (0.5 * float(col.max() - col.min()) / tbw * L_m) if len(col) > 1 else 0.0

    # Largest interior chromatic zone width curve from rectified TOP (works for ANY asset!)
    t_zones, t_protos = _segment_universal_zones(t_arr.astype(np.float32), t_m)
    top_zone_hw_pts: list[list[float]] = []
    if t_protos:
        w_m = t_zones[str(t_protos[0]["name"])]
        wys, wxs = np.where(w_m)
        if len(wxs) > 30:
            wu0 = float(wxs.min()) / tbw
            wu1 = float(wxs.max()) / tbw
            for u_d in np.linspace(wu0, wu1, 17):
                px = min(tbw - 1, max(0, int(round(float(u_d) * (tbw - 1)))))
                col = np.where(w_m[:, px])[0]
                dhw = (0.5 * float(col.max() - col.min()) / tbw * L_m) if len(col) > 1 else 0.0
                top_zone_hw_pts.append([round(float(u_d), 4), round(dhw, 4)])

    # SIDE curves (zTopM + zBottomTotalM)
    s_arr, s_m = rect_crops["side"]
    sbw, sbh = max(1, s_m.shape[1]), max(1, s_m.shape[0])
    z_top = np.zeros(n_s, dtype=np.float64)
    z_bot_tot = np.zeros(n_s, dtype=np.float64)
    for i, u in enumerate(us):
        px = min(sbw - 1, max(0, int(round(float(u) * (sbw - 1)))))
        col = np.where(s_m[:, px])[0]
        if len(col) > 1:
            z_top[i] = float(sbh - 1 - col.min()) / sbw * L_m
            z_bot_tot[i] = float(sbh - 1 - col.max()) / sbw * L_m
        elif i > 0:
            z_top[i] = z_top[i - 1]
            z_bot_tot[i] = z_bot_tot[i - 1]

    # FRONT cross-section half-width vs height (meters)
    f_arr, f_m = rect_crops["front"]
    fbh = max(1, f_m.shape[0])
    h_tot_m = float(after_diag["sideHeightOverLen"]) * L_m
    front_hw_z: list[list[float]] = []
    for i in range(17):
        v = i / 16.0
        py = min(fbh - 1, max(0, int(round((1.0 - v) * (fbh - 1)))))
        row = np.where(f_m[py, :])[0]
        hw_f = (0.5 * float(row.max() - row.min()) / fbh * h_tot_m) if len(row) > 1 else 0.0
        front_hw_z.append([round(v * h_tot_m, 4), round(hw_f, 4)])

    # Palette from rectified 4 views
    pal_chunks = [arr[m] for arr, m in rect_crops.values() if int(m.sum()) > 16]
    rect_palette: dict[str, Any] = {}
    if pal_chunks:
        all_p = np.concatenate(pal_chunks, axis=0).reshape(-1, 1, 3)
        rect_palette = _extract_material_palette(all_p, np.ones((all_p.shape[0], 1), dtype=bool))

    return {
        "ok": True,
        "sourcePath": str(ref_p),
        "rectifiedPath": str(out_p),
        "assetLenM": L_m,
        "yOriginM": y0_m,
        "rawDiagnostics": raw_diag,
        "afterDiagnostics": after_diag,
        "actionsApplied": actions_applied,
        "canonicalCurves": {
            "totalHalfWidthM": [[round(float(u), 4), round(float(v), 4)] for u, v in zip(us, total_hw)],
            "topPrimaryZoneHalfWidthM": top_zone_hw_pts,
            "zTopM": [[round(float(u), 4), round(float(v), 4)] for u, v in zip(us, z_top)],
            "zBotTotalM": [[round(float(u), 4), round(float(v), 4)] for u, v in zip(us, z_bot_tot)],
            "frontHalfWidthByZM": front_hw_z,
        },
        "materialPalette": rect_palette,
    }
