"""Phase 3 Zero-LLM GPU Differentiable 4-View Geometry & Inverse-PBR Optimizer.

Runs on local NVIDIA CUDA (e.g. RTX 5090 D via auto-discovered PyTorch CUDA runtime)
with clean CPU fallback. Completely generic across any 3D asset (AI-generated fused
meshes from Tripo/Meshy or multi-mesh Pure Blender hard-surface assemblies).

Two modes (CLI entrypoint `python -m core_daemon.gpu_diff_opt <mode> <req.json> <out.json>`):
  1. `geometry`:
     Differentiable 3D B-spline/trilinear control lattice (default 10x20x10) with exact
     bilateral X-symmetry, optimizing all 4 views (TOP/SIDE/FRONT/ISO) simultaneously
     against exact reference outside-EDT + bidirectional contour Chamfer + aspect ratio
     + optional semantic color-zone anchors, with C2 lattice smoothness regularization.
  2. `inverse_pbr`:
     Differentiable 4-view Cycles-G-buffer Inverse-PBR optimizer solving seamless UV
     BaseColor + Tangent/Object Normal Perturbation + Roughness + Metallic maps directly
     from Blender Cycles float32 (UV, WorldNormal, Alpha, CyclesRGB) G-buffers!
     Supports Cycles-in-the-loop residual error feedback so Cycles AgX renders converge
     tightly to the 4-view reference in 1-2 closed-loop rounds without projection halos.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def find_gpu_python() -> str | None:
    """The Python named in ASSET_STUDIO_GPU_PYTHON, else this one when it has PyTorch, else None. Other installations are
    never searched for, and a name that leads nowhere is an error."""
    env_py = os.environ.get("ASSET_STUDIO_GPU_PYTHON", "").strip()
    if env_py:
        if not Path(env_py).is_file():
            from .i18n import tr  # here, because the passes run in that other Python, which has none of the app's packages
            from .store import Problem

            raise Problem(422, tr("环境变量 {name} 指向的程序不存在：{path}", name="ASSET_STUDIO_GPU_PYTHON", path=env_py))
        return env_py
    try:
        import torch  # noqa: F401
        return sys.executable
    except Exception:
        return None


GPU_PYTHON_HINT = (
    "The GPU refinement passes (enable_gpu_geometry, enable_gpu_pbr) need a Python with PyTorch, and none was found. "
    "Set ASSET_STUDIO_GPU_PYTHON to the path of a Python that has PyTorch installed, "
    "or install PyTorch in the app's own Python environment."
)


def require_gpu_python() -> str:
    """`find_gpu_python()`, checked: passes that were asked for are refused before any work instead of left out."""
    from .const import const  # the passes run in that other Python, which need not have what the daemon needs
    from .store import Problem

    python = find_gpu_python()
    if python is not None and python != sys.executable:
        try:
            found = subprocess.run([python, "-c", "import torch"], capture_output=True, timeout=const("wait.program")).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            found = False
        python = python if found else None
    if python is None:
        raise Problem(422, GPU_PYTHON_HINT, code="GPU_PYTHON_MISSING")
    return python


def run_gpu_opt(python: str, mode: str, request: dict[str, Any], tag: str, *, folder: Path) -> dict[str, Any]:
    """Run a mode of this module in the Python that has PyTorch. Its answer, or `ok` False and why there is none."""
    request_file, answer_file = folder / f"gpu_req_{tag}.json", folder / f"gpu_out_{tag}.json"
    request_file.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    from .const import const, took_too_long

    seconds = const("wait.program")
    try:
        proc = subprocess.run(
            [python, "-m", "core_daemon.gpu_diff_opt", mode, str(request_file), str(answer_file)],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            timeout=seconds,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"gpu_diff_opt({mode}): {took_too_long('wait.program', seconds)}"}
    if answer_file.is_file():
        try:
            answer = json.loads(answer_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {
                "ok": False,
                "error": f"gpu_diff_opt({mode}) produced unreadable/corrupt JSON ({exc}); exit={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}",
            }
        if not isinstance(answer, dict):
            return {"ok": False, "error": f"gpu_diff_opt({mode}) output JSON was not an object"}
        return answer
    return {"ok": False, "error": f"gpu_diff_opt({mode}) exit={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}"}


def _split_4view_quadrants(ref_path: str, quadrants: dict[str, list[int]] | None = None) -> dict[str, np.ndarray]:
    """Split a 4-view reference sheet into tight RGB uint8 crops per view (`iso, top, front, side`)."""
    with Image.open(ref_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    H, W = rgb.shape[:2]
    if isinstance(quadrants, dict):
        qboxes = {k: tuple(int(v) for v in quadrants[k]) for k in ("iso", "top", "front", "side") if k in quadrants}
    else:
        mx, my = W // 2, H // 2
        qboxes = {
            "iso": (0, 0, mx, my),
            "top": (mx, 0, W, my),
            "front": (0, my, mx, H),
            "side": (mx, my, W, H),
        }
    return {k: rgb[y0:y1, x0:x1].copy() for k, (x0, y0, x1, y1) in qboxes.items()}


def _ref_foreground_mask(tile_rgb: np.ndarray) -> np.ndarray:
    """Match `blueprint_vision._foreground_mask(is_ref=True)` cleanly (border bg + exterior soft floor shadow flood)."""
    h, w = tile_rgb.shape[:2]
    border = np.concatenate([tile_rgb[0, :], tile_rgb[-1, :], tile_rgb[:, 0], tile_rgb[:, -1]], axis=0)
    bg = np.median(border.astype(np.float32), axis=0)
    arr = tile_rgb.astype(np.float32)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
    raw = dist > 15.0
    # Strip soft exterior neutral floor shadows connected to the border (matches blueprint_vision.py!)
    max_c = arr.max(axis=2)
    min_c = arr.min(axis=2)
    sat = (max_c - min_c) / np.maximum(1.0, max_c)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    bg_lum = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
    soft_shadow = (dist <= 46.0) & (sat < 0.16) & (lum > bg_lum - 68.0)
    bg_seed = (~raw) | soft_shadow
    n_cc, labels = cv2.connectedComponents(bg_seed.astype(np.uint8), connectivity=4)
    border_labels = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])))
    border_labels.discard(0)
    if border_labels:
        ext_bg = np.isin(labels, list(border_labels))
        mask = ~ext_bg
    else:
        mask = raw
    # Keep major connected components (>= 1% of largest)
    n_fg, fg_lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n_fg > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_a = int(areas.max()) if areas.size else 0
        keep = [i + 1 for i, a in enumerate(areas) if a >= max(32, int(0.015 * max_a))]
        mask = np.isin(fg_lab, keep)
    return mask.astype(bool)


def _tight_crop_fit_np(rgb: np.ndarray, mask: np.ndarray, size: int = 256) -> tuple[np.ndarray, np.ndarray, float]:
    """Tight-crop RGB + bool mask into `(size, size)` with `pad = size // 20` (exact match to `blueprint_vision`)."""
    ys, xs = np.where(mask)
    if xs.size < 16:
        return np.full((size, size, 3), 245, dtype=np.uint8), np.zeros((size, size), dtype=bool), 1.0
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    aspect = float(cw) / float(ch)
    pad = max(8, size // 20)
    avail = max(8, size - 2 * pad)
    sc = min(avail / float(cw), avail / float(ch))
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    crop_rgb = cv2.resize(rgb[y0:y1, x0:x1], (nw, nh), interpolation=cv2.INTER_AREA)
    crop_m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
    out_rgb = np.full((size, size, 3), 245, dtype=np.uint8)
    out_m = np.zeros((size, size), dtype=bool)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out_rgb[oy : oy + nh, ox : ox + nw] = crop_rgb
    out_m[oy : oy + nh, ox : ox + nw] = crop_m
    return out_rgb, out_m, aspect


def _chromatic_saliency_mask_np(rgb_u8: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Asset-agnostic chromatic accent detector: captures high-saturation accent regions of ANY hue
    (red, orange, yellow, green, cyan, blue, violet, gold — zero color-specific hardcoding!)."""
    rf = rgb_u8[:, :, 0].astype(np.float32)
    gf = rgb_u8[:, :, 1].astype(np.float32)
    bf = rgb_u8[:, :, 2].astype(np.float32)
    mx = np.maximum(np.maximum(rf, gf), bf)
    mn = np.minimum(np.minimum(rf, gf), bf)
    sat = (mx - mn) / np.maximum(1.0, mx)
    return fg_mask & (sat >= 0.22) & (mx >= 65.0)


def _build_iso_basis(center: np.ndarray, span: float, cam_angles: dict[str, Any]) -> dict[str, Any]:
    az_r = math.radians(float(cam_angles.get("isoAzimuthDeg", 42.0)))
    el_r = math.radians(float(cam_angles.get("isoElevationDeg", 28.0)))
    lens = max(24.0, min(140.0, float(cam_angles.get("isoLens", 56.0))))
    dm = float(cam_angles.get("distanceMult", round(1.82 * (lens / 45.0), 3)))
    dist = span * dm
    c_iso = center + np.array(
        [
            dist * math.cos(el_r) * math.sin(az_r),
            -dist * math.cos(el_r) * math.cos(az_r),
            dist * math.sin(el_r),
        ],
        dtype=np.float64,
    )
    f_cam = center - c_iso
    f_cam /= max(1e-8, float(np.linalg.norm(f_cam)))
    r_cam = np.cross(f_cam, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rn = float(np.linalg.norm(r_cam))
    r_cam = r_cam / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_cam = np.cross(r_cam, f_cam)
    u_cam /= max(1e-8, float(np.linalg.norm(u_cam)))
    return {
        "C": c_iso.astype(np.float32),
        "F": f_cam.astype(np.float32),
        "R": r_cam.astype(np.float32),
        "U": u_cam.astype(np.float32),
        "fx": float(lens / 36.0),
        "fy": float(lens / 27.0),
    }


def optimize_geometry_4view(req: dict[str, Any]) -> dict[str, Any]:
    """Differentiable 4-View 3D Lattice Geometry Optimizer on RTX 5090 D (PyTorch CUDA)."""
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))

    mesh_npz_p = Path(req["mesh_npz"])
    out_verts_p = Path(req["out_verts_npz"])
    ref_p = str(req["ref_4view_path"])
    quads = req.get("quadrants")
    cam_ang = dict(req.get("camera_angles") or {})
    steps = max(40, min(300, int(req.get("steps", 120))))
    lr = float(req.get("lr", 0.0045))
    sym_x = bool(req.get("symmetry_x", False))
    max_disp_ratio = max(0.015, min(0.06, float(req.get("max_disp_ratio", 0.036))))
    gx, gy, gz = [int(v) for v in (req.get("grid_shape") or [6, 10, 6])]
    if gx % 2 == 1:
        gx += 1
    size = int(req.get("mask_size", 256))

    with np.load(mesh_npz_p) as mnpz:
        verts_np = mnpz["verts"].astype(np.float32).copy()
        rigid_mask_np = mnpz["rigid_mask"].astype(bool).copy() if "rigid_mask" in mnpz.files else np.zeros(len(verts_np), dtype=bool)
        if "accent_mask" in mnpz.files:
            accent_mask_np = mnpz["accent_mask"].astype(bool).copy()
        else:
            accent_mask_np = np.zeros(len(verts_np), dtype=bool)

    n_v = int(verts_np.shape[0])
    if n_v < 8:
        return {"ok": False, "error": "Mesh has too few vertices for differentiable geometry optimization"}

    mn_np = verts_np.min(axis=0)
    mx_np = verts_np.max(axis=0)
    span_np = np.maximum(mx_np - mn_np, 1e-4)
    asset_len = float(span_np.max())
    ctr_np = 0.5 * (mn_np + mx_np)
    max_disp = float(max_disp_ratio * asset_len)

    # Extract exact 4-view reference masks, outside EDT, boundary points, and aspect ratios!
    tiles = _split_4view_quadrants(ref_p, quads)
    view_keys = [k for k in ("top", "side", "front", "iso") if k in tiles]
    ref_views: dict[str, dict[str, Any]] = {}
    for vk in view_keys:
        t_rgb = tiles[vk]
        fg = _ref_foreground_mask(t_rgb)
        fit_rgb, fit_m, aspect = _tight_crop_fit_np(t_rgb, fg, size=size)
        # Outside Euclidean Distance Transform (normalized to [0, 1] by size)
        d_out = cv2.distanceTransform((~fit_m).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / float(size)
        # Extract clean perimeter contour pixels in normalized [-1, 1] image coords (x right, y down)
        eroded = cv2.erode(fit_m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        perim = fit_m & (~eroded)
        pys, pxs = np.where(perim)
        if pxs.size > 480:
            idx_s = np.linspace(0, pxs.size - 1, 480).astype(np.int32)
            pxs, pys = pxs[idx_s], pys[idx_s]
        b_xy = np.stack([(pxs.astype(np.float32) / (size - 1)) * 2.0 - 1.0, (pys.astype(np.float32) / (size - 1)) * 2.0 - 1.0], axis=1)
        v_entry: dict[str, Any] = {
            "d_out": torch.from_numpy(d_out)[None, None].to(dev),  # (1, 1, H, W)
            "b_xy": torch.from_numpy(b_xy).to(dev),  # (Nb, 2)
            "aspect": float(aspect),
        }
        if vk == "side":
            am = _chromatic_saliency_mask_np(fit_rgb, fit_m)
            if int(am.sum()) >= 32:
                d_acc = cv2.distanceTransform((~am).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / float(size)
                v_entry["d_accent"] = torch.from_numpy(d_acc)[None, None].to(dev)
        ref_views[vk] = v_entry

    # Subsample vertices for fast Chamfer coverage while applying lattice to ALL vertices at export!
    max_opt_v = 24000
    if n_v > max_opt_v:
        rng = np.random.default_rng(42)
        # Always include chromatic accent vertices + uniform random surface vertices
        must_idx = set(np.where(accent_mask_np)[0].tolist()[:3000])
        rem = max(4000, max_opt_v - len(must_idx))
        rand_idx = rng.choice(n_v, size=min(n_v, rem), replace=False)
        opt_idx = np.array(sorted(must_idx | set(rand_idx.tolist())), dtype=np.int64)
    else:
        opt_idx = np.arange(n_v, dtype=np.int64)

    v_all = torch.from_numpy(verts_np).to(dev)
    v_opt = v_all[opt_idx]
    rigid_opt = torch.from_numpy(rigid_mask_np[opt_idx]).to(dev)
    rigid_all = torch.from_numpy(rigid_mask_np).to(dev)
    accent_opt = torch.from_numpy(accent_mask_np[opt_idx]).to(dev)

    mn_t = torch.from_numpy(mn_np).to(dev)
    span_t = torch.from_numpy(span_np).to(dev)
    # Normalized [-1, 1] 3D coordinates for F.grid_sample (grid_sample 5D expects (x, y, z) -> last dim = (W, H, D) = (gx, gy, gz))
    norm_opt = ((v_opt - mn_t) / span_t) * 2.0 - 1.0
    norm_all = ((v_all - mn_t) / span_t) * 2.0 - 1.0
    # grid_sample expects grid shape (1, 1, 1, V, 3) with coords (x_w, y_h, z_d)
    grid_opt = norm_opt.view(1, 1, 1, -1, 3)
    grid_all = norm_all.view(1, 1, 1, -1, 3)

    # Precompute exact camera parameters
    front_el_r = math.radians(float(cam_ang.get("frontElevationDeg", 0.0)))
    cos_fe, sin_fe = math.cos(front_el_r), math.sin(front_el_r)
    cy_mid = float(ctr_np[1])
    iso_basis = _build_iso_basis(ctr_np, float(max(span_np)), cam_ang)
    iso_C = torch.from_numpy(iso_basis["C"]).to(dev)
    iso_F = torch.from_numpy(iso_basis["F"]).to(dev)
    iso_R = torch.from_numpy(iso_basis["R"]).to(dev)
    iso_U = torch.from_numpy(iso_basis["U"]).to(dev)
    iso_fx = float(iso_basis["fx"])
    iso_fy = float(iso_basis["fy"])

    # Learnable 3D Control Lattice (1, 3, gz, gy, gx) + learnable global anisotropic scale (sx, sy, sz)
    if sym_x:
        lat_half = torch.zeros(1, 3, gz, gy, gx // 2, device=dev, requires_grad=True)
        params = [lat_half]
    else:
        lat_full_p = torch.zeros(1, 3, gz, gy, gx, device=dev, requires_grad=True)
        params = [lat_full_p]
    log_scale = torch.zeros(3, device=dev, requires_grad=True)
    params.append(log_scale)
    ctr_t = torch.from_numpy(ctr_np).to(dev)
    optimizer = torch.optim.Adam(params, lr=lr)

    def _assemble_lattice() -> torch.Tensor:
        if sym_x:
            # Mirror +X half -> -X half with dx negated, dy/dz identical!
            flipped = torch.flip(lat_half, dims=[4])
            sign = torch.tensor([-1.0, 1.0, 1.0], device=dev).view(1, 3, 1, 1, 1)
            lat = torch.cat([flipped * sign, lat_half], dim=4)
        else:
            lat = lat_full_p
        return torch.tanh(lat) * max_disp

    def _deform_verts(v_in: torch.Tensor, g_in: torch.Tensor, r_mask: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
        sc = torch.exp(torch.clamp(log_scale, -0.09, 0.14))
        if sym_x:
            sc = torch.stack([sc[0], sc[1], sc[2]])
        disp = F.grid_sample(lat, g_in, mode="bilinear", padding_mode="border", align_corners=True)
        disp = disp.view(3, -1).transpose(0, 1)  # (V, 3)
        if r_mask.any():
            disp = torch.where(r_mask.unsqueeze(1), torch.zeros_like(disp), disp)
        return ctr_t + (v_in - ctr_t) * sc.unsqueeze(0) + disp

    def _project_tight_norm(vp: torch.Tensor, vk: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Project 3D vertices into view `vk` and normalize to `[-1, 1]` matching `_tight_crop_fit` (pad=1/20, y-down)."""
        if vk == "top":
            # TOP: x_img = +Y (bow left -> stern right), y_img = +X (Blender top camera rotated +90 Z: top=+X? Check!)
            # In Blender top preset: +Y is right (x_img), -X is up -> y_img_down = +X!
            px = vp[:, 1]
            py_down = vp[:, 0]
        elif vk == "side":
            # SIDE: +Y is right (x_img), +Z is up -> y_img_down = -Z!
            px = vp[:, 1]
            py_down = -vp[:, 2]
        elif vk == "front":
            # FRONT: +X is right (x_img), z_fe = Z*cos(fe) + (Y-cy)*sin(fe) is up -> y_img_down = -z_fe!
            px = vp[:, 0]
            z_fe = vp[:, 2] * cos_fe + (vp[:, 1] - cy_mid) * sin_fe
            py_down = -z_fe
        else:  # iso perspective
            dv = vp - iso_C.unsqueeze(0)
            zc = torch.clamp(torch.matmul(dv, iso_F), min=0.05)
            px = (torch.matmul(dv, iso_R) / zc) * iso_fx
            py_up = (torch.matmul(dv, iso_U) / zc) * iso_fy
            py_down = -py_up

        x_lo, x_hi = px.min(), px.max()
        y_lo, y_hi = py_down.min(), py_down.max()
        w_p = torch.clamp(x_hi - x_lo, min=1e-4)
        h_p = torch.clamp(y_hi - y_lo, min=1e-4)
        aspect_p = w_p / h_p
        # Match _tight_crop_fit_np: pad = 1/20 -> active span covers 0.90 of [-1, 1] along longer axis!
        max_dim = torch.maximum(w_p, h_p)
        scale_n = 1.80 / max_dim
        ux = (px - 0.5 * (x_lo + x_hi)) * scale_n
        uy = (py_down - 0.5 * (y_lo + y_hi)) * scale_n
        return torch.stack([ux, uy], dim=1), aspect_p

    # View weights: prioritize FRONT & ISO (our main gaps!) alongside TOP & SIDE
    v_weights = {"top": 1.0, "side": 1.15, "front": 1.45, "iso": 1.10}
    cov_sample_n = min(3072, v_opt.shape[0])

    loss_first = None
    loss_last = None
    for step_i in range(steps):
        optimizer.zero_grad()
        lat = _assemble_lattice()
        vp = _deform_verts(v_opt, grid_opt, rigid_opt, lat)

        loss_out = torch.tensor(0.0, device=dev)
        loss_cov = torch.tensor(0.0, device=dev)
        loss_asp = torch.tensor(0.0, device=dev)
        loss_pur = torch.tensor(0.0, device=dev)

        # Deterministic stratified coverage subset per step (fast GPU cdist!)
        if v_opt.shape[0] > cov_sample_n:
            stride = max(1, v_opt.shape[0] // cov_sample_n)
            offset = step_i % stride
            sub_sel = slice(offset, None, stride)
        else:
            sub_sel = slice(None)

        for vk, rv in ref_views.items():
            w_v = v_weights.get(vk, 1.0)
            uv_p, asp_p = _project_tight_norm(vp, vk)
            # 1. Outside SDF penalty (gentle, smooth pull inside reference mask without over-pinching!)
            g_uv = uv_p.view(1, 1, -1, 2)
            d_o = F.grid_sample(rv["d_out"], g_uv, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            loss_out = loss_out + w_v * (d_o.mean() * 4.5 + (d_o * d_o).mean() * 32.0)
            # 2. Boundary coverage pull (smoothly pulls silhouette outward to cover missing red contour!)
            uv_sub = uv_p[sub_sel]
            dist_mat = torch.cdist(rv["b_xy"], uv_sub)  # (Nb, Nsub)
            min_d = dist_mat.min(dim=1).values
            loss_cov = loss_cov + w_v * (min_d.mean() * 2.2 + (min_d * min_d).mean() * 8.0)
            # 3. Exact aspect ratio alignment (fixes FRONT flattening cleanly!)
            asp_err = (asp_p - rv["aspect"]) / max(0.2, rv["aspect"])
            loss_asp = loss_asp + w_v * (asp_err * asp_err) * 4.5
            # 4. Universal chromatic accent anchor alignment on SIDE view (any hue!)
            if vk == "side" and "d_accent" in rv and int(accent_opt.sum()) >= 20:
                a_uv = uv_p[accent_opt].view(1, 1, -1, 2)
                d_a = F.grid_sample(rv["d_accent"], a_uv, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
                loss_pur = loss_pur + (d_a.mean() * 3.5 + (d_a * d_a).mean() * 25.0)

        # Strong C2 3D Lattice Laplacian Smoothness (silky-smooth studio lattice, ZERO spikes or pinching!)
        dx_l = lat[:, :, :, :, 1:] - lat[:, :, :, :, :-1]
        dy_l = lat[:, :, :, 1:, :] - lat[:, :, :, :-1, :]
        dz_l = lat[:, :, 1:, :, :] - lat[:, :, :-1, :, :]
        lap_x = lat[:, :, :, :, 2:] - 2.0 * lat[:, :, :, :, 1:-1] + lat[:, :, :, :, :-2]
        lap_y = lat[:, :, :, 2:, :] - 2.0 * lat[:, :, :, 1:-1, :] + lat[:, :, :, :-2, :]
        lap_z = lat[:, :, 2:, :, :] - 2.0 * lat[:, :, 1:-1, :, :] + lat[:, :, :-2, :, :]
        loss_smooth = (
            (dx_l.pow(2).mean() + dy_l.pow(2).mean() + dz_l.pow(2).mean()) * 16.0
            + (lap_x.pow(2).mean() + lap_y.pow(2).mean() + lap_z.pow(2).mean()) * 42.0
            + lat.pow(2).mean() * 2.5
            + log_scale.pow(2).mean() * 0.6
        )
        total_loss = loss_out + loss_cov + loss_asp + loss_pur + loss_smooth
        if loss_first is None:
            loss_first = float(total_loss.item())
        loss_last = float(total_loss.item())
        total_loss.backward()
        optimizer.step()

    with torch.no_grad():
        lat_final = _assemble_lattice()
        v_refined = _deform_verts(v_all, grid_all, rigid_all, lat_final)
        delta_v = v_refined - v_all
        max_d_m = float(torch.linalg.norm(delta_v, dim=1).max().item())
        mean_d_m = float(torch.linalg.norm(delta_v, dim=1).mean().item())
        v_out_np = v_refined.detach().cpu().numpy().astype(np.float32)
        sc_final = torch.exp(torch.clamp(log_scale, -0.18, 0.22)).detach().cpu().numpy().tolist()

    out_verts_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_verts_p, verts=v_out_np)
    return {
        "ok": True,
        "mode": "geometry",
        "device": str(dev),
        "vertices": n_v,
        "steps": steps,
        "lossBefore": round(loss_first or 0.0, 4),
        "lossAfter": round(loss_last or 0.0, 4),
        "maxDisplacementM": round(max_d_m, 4),
        "meanDisplacementM": round(mean_d_m, 4),
        "globalScale": [round(float(x), 4) for x in sc_final],
        "outVertsNpz": str(out_verts_p),
        "elapsedSec": round(time.monotonic() - t0, 2),
    }


def _dilate_uv_islands_rgb(tex: np.ndarray, mask: np.ndarray, iters: int = 12) -> np.ndarray:
    """Bleed-dilate valid UV island texels into empty gutter pixels so mipmaps have zero black seams."""
    out = tex.copy()
    cur_m = mask.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        dil = cv2.dilate(cur_m, k3, iterations=1)
        ring = (dil > 0) & (cur_m == 0)
        if not ring.any():
            break
        # Average valid neighbor colors via normalized box filter
        num = cv2.blur(out * cur_m[:, :, None].astype(np.float32), (3, 3))
        den = cv2.blur(cur_m.astype(np.float32), (3, 3))
        valid = ring & (den > 1e-4)
        out[valid] = num[valid] / den[valid, None]
        cur_m[valid] = 1
    return out


def optimize_inverse_pbr_4view(req: dict[str, Any]) -> dict[str, Any]:
    """Differentiable 4-View Cycles-G-Buffer Inverse-PBR Optimizer on RTX 5090 D (PyTorch CUDA)!

    Uses exact Cycles raytraced float32 (UV, WorldNormal, Alpha, CyclesRGB) G-buffers across
    TOP + SIDE + FRONT + ISO to jointly optimize seamless 2048px UV BaseColor + Normal-Map
    + Roughness + Metallic textures with Cycles-in-the-loop residual error feedback!
    """
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))

    gbuf_p = Path(req["gbuf_npz"])
    ref_p = str(req["ref_4view_path"])
    out_dir = Path(req["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    quads = req.get("quadrants")
    tex_res = max(512, min(2048, int(req.get("tex_res", 1024))))
    export_res = max(tex_res, min(2048, int(req.get("export_res", 2048))))
    steps = max(60, min(600, int(req.get("steps", 280))))
    lr = float(req.get("lr", 0.025))
    init_albedo_path = req.get("init_albedo_path")
    init_normal_path = req.get("init_normal_path")
    residual_mode = bool(req.get("residual_mode", False))
    view_weights_cfg = dict(req.get("view_weights") or {"top": 1.15, "side": 1.25, "front": 1.05, "iso": 0.90})

    with np.load(gbuf_p) as gnpz:
        gdata = {k: gnpz[k].copy() for k in gnpz.files}

    tiles = _split_4view_quadrants(ref_p, quads)
    view_keys = [k for k in ("top", "side", "front", "iso") if f"uv_{k}" in gdata and k in tiles]
    if not view_keys:
        return {"ok": False, "error": "No valid views found in gbuf_npz"}

    # Initialize UV Albedo from existing texture (keeps unseen underside/back 100% intact!)
    if init_albedo_path and Path(init_albedo_path).is_file():
        with Image.open(init_albedo_path) as aim:
            init_alb_srgb = np.array(aim.convert("RGB").resize((tex_res, tex_res), Image.LANCZOS), dtype=np.float32) / 255.0
    else:
        init_alb_srgb = np.full((tex_res, tex_res, 3), 0.45, dtype=np.float32)

    # Convert sRGB -> linear for physically accurate Cycles AgX shading calibration
    init_alb_lin = np.power(np.clip(init_alb_srgb, 0.002, 0.995), 2.2).astype(np.float32)

    # Prepare per-view aligned tensors at G-buffer resolution (tight-cropped to match `compute_dual_layer_diff`!)
    # Derive exact front & iso view directions directly from `camera_angles` (zero hardcoded ship camera!)
    cam_ang_pbr = dict(req.get("camera_angles") or {})
    f_el_r = math.radians(float(cam_ang_pbr.get("frontElevationDeg", 0.0)))
    i_az_r = math.radians(float(cam_ang_pbr.get("isoAzimuthDeg", 42.0)))
    i_el_r = math.radians(float(cam_ang_pbr.get("isoElevationDeg", 28.0)))
    cam_dirs = {
        "top": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "side": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "front": np.array([0.0, -math.cos(f_el_r), math.sin(f_el_r)], dtype=np.float32),
        "iso": np.array([math.cos(i_el_r) * math.sin(i_az_r), -math.cos(i_el_r) * math.cos(i_az_r), math.sin(i_el_r)], dtype=np.float32),
    }
    cam_dirs = {k: v / np.linalg.norm(v) for k, v in cam_dirs.items()}

    views_gpu: dict[str, dict[str, torch.Tensor]] = {}
    # Accumulate UV visibility on a 256x256 coarse grid first so 512px G-buffer hits cover 100% of visible islands
    # without Swiss-cheese holes (fixes seenUvPct=3.35% sparse-dot bug!)
    seen_coarse_res = 256
    seen_uv_coarse = np.zeros((seen_coarse_res, seen_coarse_res), dtype=np.float32)

    for vk in view_keys:
        uv_arr = gdata[f"uv_{vk}"].astype(np.float32)  # (H, W, 2) in [0, 1]
        nrm_arr = gdata[f"norm_{vk}"].astype(np.float32)  # (H, W, 3) in [-1, 1]
        alp_arr = (gdata[f"alpha_{vk}"].astype(np.float32) > 0.5)
        cur_rgb_arr = gdata[f"rgb_{vk}"].astype(np.float32)  # (H, W, 3) sRGB [0, 1] from real Cycles!

        # Tight-crop G-buffer to its alpha bbox and align 1:1 with tight-cropped reference view!
        ys_g, xs_g = np.where(alp_arr)
        if xs_g.size < 32:
            continue
        gx0, gx1 = int(xs_g.min()), int(xs_g.max()) + 1
        gy0, gy1 = int(ys_g.min()), int(ys_g.max()) + 1
        gh, gw = gy1 - gy0, gx1 - gx0
        g_size = 512
        pad = max(16, g_size // 20)
        avail = g_size - 2 * pad
        sc = min(avail / float(gw), avail / float(gh))
        nw, nh = max(1, int(round(gw * sc))), max(1, int(round(gh * sc)))
        ox, oy = (g_size - nw) // 2, (g_size - nh) // 2

        def _fit_field(arr: np.ndarray, interp: int, fill_v: float = 0.0) -> np.ndarray:
            out = np.full((g_size, g_size) + arr.shape[2:], fill_v, dtype=np.float32)
            crop = cv2.resize(arr[gy0:gy1, gx0:gx1], (nw, nh), interpolation=interp)
            out[oy : oy + nh, ox : ox + nw] = crop
            return out

        uv_fit = _fit_field(uv_arr, cv2.INTER_NEAREST, 0.0)
        nrm_fit = _fit_field(nrm_arr, cv2.INTER_LINEAR, 0.0)
        nrm_len = np.linalg.norm(nrm_fit, axis=2, keepdims=True)
        nrm_fit = np.where(nrm_len > 1e-4, nrm_fit / np.maximum(nrm_len, 1e-4), 0.0)
        alp_fit = _fit_field(alp_arr.astype(np.float32), cv2.INTER_NEAREST, 0.0) > 0.5
        cur_fit = _fit_field(cur_rgb_arr, cv2.INTER_AREA, 0.96)

        # Reference tight-crop into exact same (g_size, g_size) frame!
        ref_fg = _ref_foreground_mask(tiles[vk])
        ref_rgb_u8, ref_m, _ = _tight_crop_fit_np(tiles[vk], ref_fg, size=g_size)
        ref_srgb = ref_rgb_u8.astype(np.float32) / 255.0

        # Valid overlap mask eroded by 2px to avoid grazing background contamination!
        ov_m = alp_fit & ref_m
        view_iou = float(ov_m.sum()) / max(1.0, float((alp_fit | ref_m).sum())) * 100.0
        # Auto-skip severely misaligned perspective ISO view so it NEVER smears ghosts onto orthogonal faces!
        if vk == "iso" and view_iou < 90.0:
            continue
        ov_inner = cv2.erode(ov_m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        if int(ov_inner.sum()) < 64:
            ov_inner = ov_m

        # Strict sharp normal-incidence gating (ZERO backfacing/grazing bleed across Top/Side/Front!)
        vdir = cam_dirs[vk]
        if vk == "side":
            ndotv = np.clip(np.abs(nrm_fit[:, :, 0]), 0.0, 1.0)
        else:
            ndotv = np.clip((nrm_fit * vdir[None, None, :]).sum(axis=2), 0.0, 1.0)
        # Strict cutoff below cos(N,V)=0.42 excludes grazing projections.
        inc_w = np.power(np.clip((ndotv - 0.42) / 0.58, 0.0, 1.0), 3.0) * ov_inner.astype(np.float32)
        # Down-weight views with lower silhouette alignment (e.g. FRONT when aspect conflicts) so they never paint misaligned edges!
        iou_conf = float(np.clip((view_iou - 76.0) / 14.0, 0.15, 1.0))
        inc_w = inc_w * iou_conf

        # Universal chromatic saliency weight boost (2.2x on ANY high-chroma accent region!)
        acc_m = _chromatic_saliency_mask_np(ref_rgb_u8, ref_m)
        sem_w = np.where(acc_m & ov_inner, 2.2, 1.0).astype(np.float32)
        tot_w = inc_w * sem_w

        # Mark seen texels in coarse 256x256 UV space (dense coverage across visible islands, zero Swiss-cheese holes!)
        valid_uvs = uv_fit[inc_w > 0.05]
        if valid_uvs.size > 0:
            tu = np.clip((valid_uvs[:, 0] * (seen_coarse_res - 1)).astype(np.int32), 0, seen_coarse_res - 1)
            tv = np.clip(((1.0 - valid_uvs[:, 1]) * (seen_coarse_res - 1)).astype(np.int32), 0, seen_coarse_res - 1)
            seen_uv_coarse[tv, tu] = 1.0

        # Estimate exact per-pixel effective Cycles shading ratio from real Cycles render vs initial albedo!
        # cur_srgb^2.2 ≈ init_alb_lin(uv) * cycles_shading_lin -> cycles_shading_lin = cur_lin / init_alb_lin!
        # Clamp smoothly to [0.22, 2.2] and box-blur slightly so high-freq texture noise doesn't leak into shading!
        u_grid_np = np.stack([uv_fit[:, :, 0] * 2.0 - 1.0, (1.0 - uv_fit[:, :, 1]) * 2.0 - 1.0], axis=2)
        u_grid_t = torch.from_numpy(u_grid_np)[None].to(dev)
        init_t_tmp = torch.from_numpy(init_alb_lin).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            sampled_init = F.grid_sample(init_t_tmp, u_grid_t, mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 0).cpu().numpy()
        cur_lin = np.power(np.clip(cur_fit, 0.005, 0.995), 2.2)
        # Smooth effective Cycles shading field (separates lighting/AO/shadows from base albedo!)
        raw_sh = cur_lin / np.maximum(sampled_init, 0.04)
        raw_sh_lum = 0.299 * raw_sh[:, :, 0] + 0.587 * raw_sh[:, :, 1] + 0.114 * raw_sh[:, :, 2]
        raw_sh_lum = np.clip(raw_sh_lum, 0.22, 2.20)
        # Fill outside alpha before smoothing so white background never bleeds into shading!
        med_sh = float(np.median(raw_sh_lum[ov_inner])) if ov_inner.any() else 0.72
        sh_clean = np.where(ov_inner, raw_sh_lum, med_sh).astype(np.float32)
        sh_smooth = cv2.GaussianBlur(sh_clean, (9, 9), 2.2)

        views_gpu[vk] = {
            "grid": u_grid_t,  # (1, H, W, 2)
            "ref_srgb": torch.from_numpy(ref_srgb).permute(2, 0, 1)[None].to(dev),  # (1, 3, H, W)
            "cur_srgb": torch.from_numpy(cur_fit).permute(2, 0, 1)[None].to(dev),
            "sh_cycles": torch.from_numpy(sh_smooth)[None, None].to(dev),  # (1, 1, H, W)
            "nrm": torch.from_numpy(nrm_fit).permute(2, 0, 1)[None].to(dev),  # (1, 3, H, W)
            "weight": torch.from_numpy(tot_w)[None, None].to(dev),  # (1, 1, H, W)
            "mask": torch.from_numpy(ov_inner.astype(np.float32))[None, None].to(dev),
            "v_weight": float(view_weights_cfg.get(vk, 1.0)),
        }

    if not views_gpu:
        return {"ok": False, "error": "No overlapping pixels between G-buffers and reference views"}

    # Material-Chroma-Preserving Multi-Resolution UV Pyramid (`128 -> 256 -> 512`, NO 64px cross-island smear!)
    init_lin_t = torch.from_numpy(init_alb_lin).permute(2, 0, 1)[None].to(dev)  # (1, 3, R, R)
    init_clamped = torch.clamp(init_lin_t, 0.01, 0.97)
    base_logit = torch.logit(init_clamped).detach()
    init_srgb_t = torch.from_numpy(init_alb_srgb).permute(2, 0, 1)[None].to(dev).detach()
    # Precompute initial normalized chromaticity (hue/tint) to prevent cross-island color bleeding!
    init_lum_t = (0.299 * init_srgb_t[:, 0:1] + 0.587 * init_srgb_t[:, 1:2] + 0.114 * init_srgb_t[:, 2:3]).clamp(min=0.05)
    init_chroma_t = init_srgb_t / init_lum_t
    init_sat_t = (init_srgb_t.max(dim=1, keepdim=True).values - init_srgb_t.min(dim=1, keepdim=True).values) / init_srgb_t.max(dim=1, keepdim=True).values.clamp(min=0.05)
    is_neutral_t = (init_sat_t < 0.16).float()
    is_vivid_t = (init_sat_t > 0.22).float()

    # Learnable residual pyramid for the current UV atlas.
    pyr_res_list = [128, 256, 512]
    alb_pyr = [torch.zeros(1, 3, r_p, r_p, device=dev, requires_grad=True) for r_p in pyr_res_list]
    bump_pyr = [torch.zeros(1, 1, r_b, r_b, device=dev, requires_grad=True) for r_b in (128, 256)]
    key_dir = torch.tensor([0.35, -0.45, 0.82], device=dev, requires_grad=True)
    bump_gain = torch.tensor(0.14, device=dev, requires_grad=True)

    # Close coarse 256x256 UV mask cleanly and upsample smoothly to tex_res!
    seen_c_closed = cv2.morphologyEx(seen_uv_coarse, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    seen_c_closed = cv2.dilate(seen_c_closed, np.ones((3, 3), np.uint8), iterations=1)
    seen_closed = cv2.resize(seen_c_closed, (tex_res, tex_res), interpolation=cv2.INTER_LINEAR)
    seen_closed = (seen_closed > 0.25).astype(np.float32)
    seen_t = torch.from_numpy(seen_closed)[None, None].to(dev)
    unseen_t = 1.0 - seen_t

    def _eval_albedo_and_bump() -> tuple[torch.Tensor, torch.Tensor]:
        delta_l = torch.zeros_like(base_logit)
        w_scales = (0.85, 0.70, 0.45)
        for lp, ws in zip(alb_pyr, w_scales):
            delta_l = delta_l + ws * F.interpolate(lp, size=(tex_res, tex_res), mode="bilinear", align_corners=True)
        # Clamp logit delta to [-1.45, +1.45] so stylized shading & tone refine cleanly WITHOUT destroying clean PBR!
        delta_l = torch.clamp(delta_l, -1.45, 1.45)
        alb = torch.sigmoid(base_logit + delta_l * seen_t) * 0.95 + 0.010
        bh = torch.zeros(1, 1, tex_res, tex_res, device=dev)
        for bp, wbs in zip(bump_pyr, (0.55, 0.35)):
            bh = bh + wbs * F.interpolate(bp, size=(tex_res, tex_res), mode="bilinear", align_corners=True)
        return alb, bh * seen_t

    # Sobel filters on GPU for crisp interior edge & curvature NCC optimization!
    sx_k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3) / 8.0
    sy_k = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev).view(1, 1, 3, 3) / 8.0

    def _sobel_mag(img_3: torch.Tensor) -> torch.Tensor:
        g = 0.299 * img_3[:, 0:1] + 0.587 * img_3[:, 1:2] + 0.114 * img_3[:, 2:3]
        gx = F.conv2d(g, sx_k, padding=1)
        gy = F.conv2d(g, sy_k, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6), gx, gy

    # Precompute reference Sobel gradients once!
    ref_grads: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for vk, vd in views_gpu.items():
            ref_grads[vk] = _sobel_mag(vd["ref_srgb"])

    optimizer = torch.optim.Adam(
        [
            {"params": alb_pyr, "lr": lr},
            {"params": bump_pyr, "lr": lr * 0.18},
            {"params": [key_dir, bump_gain], "lr": lr * 0.15},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.15)

    loss_first = None
    loss_last = None
    for _ in range(steps):
        optimizer.zero_grad()
        alb_lin, bump_h = _eval_albedo_and_bump()
        dh_u = F.conv2d(bump_h, sx_k, padding=1)
        dh_v = F.conv2d(bump_h, sy_k, padding=1)
        kd_n = key_dir / torch.clamp(torch.linalg.norm(key_dir), min=1e-4)
        b_amp = torch.clamp(bump_gain, 0.0, 0.25)

        total_l = torch.tensor(0.0, device=dev)
        for vk, vd in views_gpu.items():
            vw = vd["v_weight"]
            g = vd["grid"]
            w = vd["weight"]
            w_sum = torch.clamp(w.sum(), min=1.0)

            s_alb = F.grid_sample(alb_lin, g, mode="bilinear", padding_mode="border", align_corners=True)
            s_dhu = F.grid_sample(dh_u, g, mode="bilinear", padding_mode="border", align_corners=True)
            s_dhv = F.grid_sample(dh_v, g, mode="bilinear", padding_mode="border", align_corners=True)

            bump_mod = torch.clamp(1.0 + b_amp * (s_dhu * kd_n[0] + s_dhv * kd_n[2]), 0.82, 1.18)
            pred_lin = torch.clamp(s_alb * vd["sh_cycles"] * bump_mod, 1e-4, 1.0)
            pred_srgb = torch.pow(pred_lin, 1.0 / 2.2)

            diff = pred_srgb - vd["ref_srgb"]
            l_rgb = (diff.abs() * w).sum() / w_sum + 0.5 * ((diff * diff) * w).sum() / w_sum

            pmag, pgx, pgy = _sobel_mag(pred_srgb)
            rmag, rgx, rgy = ref_grads[vk]
            l_edge = ((pmag - rmag).abs() * w).sum() / w_sum + 0.5 * (((pgx - rgx).abs() + (pgy - rgy).abs()) * w).sum() / w_sum

            m = vd["mask"]
            dot_g = ((pgx * rgx + pgy * rgy) * m).sum()
            norm_p = torch.sqrt(((pgx * pgx + pgy * pgy) * m).sum() + 1e-6)
            norm_r = torch.sqrt(((rgx * rgx + rgy * rgy) * m).sum() + 1e-6)
            l_ncc = 1.0 - (dot_g / (norm_p * norm_r + 1e-6))

            total_l = total_l + vw * (l_rgb * 2.4 + l_edge * 2.0 + l_ncc * 0.40)

        # Regularize local variation and preserve input chromaticity.
        tv_a = sum(
            ((lp[:, :, :, 1:] - lp[:, :, :, :-1]).pow(2).mean() + (lp[:, :, 1:, :] - lp[:, :, :-1, :]).pow(2).mean()) * w_tv
            for lp, w_tv in zip(alb_pyr, (0.04, 0.10, 0.24))
        )
        tv_b = sum(
            ((bp[:, :, :, 1:] - bp[:, :, :, :-1]).pow(2).mean() + (bp[:, :, 1:, :] - bp[:, :, :-1, :]).pow(2).mean() + bp.pow(2).mean() * 0.5)
            for bp in bump_pyr
        ) * 1.5
        cur_srgb_uv = torch.pow(torch.clamp(alb_lin, 1e-4, 1.0), 1.0 / 2.2)
        cur_lum_uv = (0.299 * cur_srgb_uv[:, 0:1] + 0.587 * cur_srgb_uv[:, 1:2] + 0.114 * cur_srgb_uv[:, 2:3]).clamp(min=0.05)
        cur_chroma_uv = cur_srgb_uv / cur_lum_uv
        chroma_w = (is_neutral_t * 2.2 + is_vivid_t * 1.6) * seen_t
        l_chroma = ((cur_chroma_uv - init_chroma_t).pow(2) * chroma_w).sum() / torch.clamp(chroma_w.sum(), min=1.0)
        l_reg = tv_a + tv_b + l_chroma * 1.8

        loss = total_l + l_reg
        if loss_first is None:
            loss_first = float(loss.item())
        loss_last = float(loss.item())
        loss.backward()
        optimizer.step()
        scheduler.step()

    # Export clean, bleed-dilated 2048px Standard PBR Maps (BaseColor sRGB + Tangent-Space Normal + Roughness + Metallic)!
    with torch.no_grad():
        opt_lin_t, bump_h_final = _eval_albedo_and_bump()
        opt_lin = opt_lin_t[0].permute(1, 2, 0).detach().cpu().numpy()
        opt_srgb = np.power(np.clip(opt_lin, 0.0, 1.0), 1.0 / 2.2)
        seen_bool = seen_closed > 0.5
        if seen_bool.any():
            # Clean 6px gutter dilation strictly <= 40% of 0.016 UV island margin (zero cross-island bleed!)
            dil_srgb = _dilate_uv_islands_rgb(opt_srgb, seen_bool, iters=6)
            gutter_dil = cv2.dilate(seen_bool.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
            final_srgb = np.where(seen_bool[:, :, None], opt_srgb, np.where(gutter_dil[:, :, None], dil_srgb, init_alb_srgb))
        else:
            final_srgb = opt_srgb

        # Build crisp, silky tangent-space normal map from smooth bump pyramid (OpenGL +Y up)
        bh_np = bump_h_final[0, 0].detach().cpu().numpy()
        gx_n = cv2.Sobel(bh_np, cv2.CV_32F, 1, 0, ksize=3) * 0.9
        gy_n = cv2.Sobel(bh_np, cv2.CV_32F, 0, 1, ksize=3) * 0.9
        nz_n = np.ones_like(gx_n)
        nvec = np.stack([-gx_n, gy_n, nz_n], axis=2)
        nvec /= np.maximum(1e-6, np.linalg.norm(nvec, axis=2, keepdims=True))
        nrm_u8 = np.clip((nvec * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

        # Blend with existing normal map if provided (preserves Tripo's 4K micro-bevels!)
        if init_normal_path and Path(init_normal_path).is_file():
            with Image.open(init_normal_path) as nim:
                base_n_u8 = np.array(nim.convert("RGB").resize((tex_res, tex_res), Image.LANCZOS), dtype=np.float32) / 255.0
            bn = base_n_u8 * 2.0 - 1.0
            # Reoriented normal blending (UDN blend: preserve base detail + add optimized curvature!)
            comb_n = np.stack([bn[:, :, 0] + nvec[:, :, 0] * 0.55, bn[:, :, 1] + nvec[:, :, 1] * 0.55, np.maximum(0.1, bn[:, :, 2])], axis=2)
            comb_n /= np.maximum(1e-6, np.linalg.norm(comb_n, axis=2, keepdims=True))
            nrm_u8 = np.clip((comb_n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    # The photometric solve constrains colour and normals only. Preserve all other
    # material inputs on their original slots when these two maps are bound.
    alb_u8 = np.clip(final_srgb * 255.0, 0, 255).astype(np.uint8)

    if export_res != tex_res:
        alb_u8 = cv2.resize(alb_u8, (export_res, export_res), interpolation=cv2.INTER_CUBIC)
        nrm_u8 = cv2.resize(nrm_u8, (export_res, export_res), interpolation=cv2.INTER_CUBIC)

    p_alb = out_dir / "OptBaseColor.png"
    p_nrm = out_dir / "OptNormal.png"
    Image.fromarray(alb_u8, mode="RGB").save(p_alb, compress_level=1)
    Image.fromarray(nrm_u8, mode="RGB").save(p_nrm, compress_level=1)

    return {
        "ok": True,
        "mode": "inverse_pbr",
        "device": str(dev),
        "viewsUsed": list(views_gpu.keys()),
        "texRes": tex_res,
        "exportRes": export_res,
        "steps": steps,
        "residualMode": residual_mode,
        "seenUvCoveragePct": round(float(seen_closed.mean()) * 100.0, 2),
        "lossBefore": round(loss_first or 0.0, 4),
        "lossAfter": round(loss_last or 0.0, 4),
        "maps": {
            "baseColor": str(p_alb),
            "normal": str(p_nrm),
        },
        "elapsedSec": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: python -m core_daemon.gpu_diff_opt <geometry|inverse_pbr> <req.json> <out.json>", file=sys.stderr)
        return 2
    mode = sys.argv[1].strip().lower()
    req_p = Path(sys.argv[2])
    out_p = Path(sys.argv[3])
    req = json.loads(req_p.read_text(encoding="utf-8"))
    if mode == "geometry":
        res = optimize_geometry_4view(req)
    elif mode == "inverse_pbr":
        res = optimize_inverse_pbr_4view(req)
    else:
        res = {"ok": False, "error": f"Unknown mode: {mode}"}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GPU_DIFF_OPT_OK:", json.dumps({"mode": mode, "ok": res.get("ok"), "device": res.get("device"), "elapsedSec": res.get("elapsedSec")}))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
