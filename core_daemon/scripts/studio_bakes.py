"""Stage 1 (Ready Check) and Stage 2 (Measure the Shape — Geometry Bakes) of the Standard Material Process.

Pure-NumPy geometry math, rasterization, 3D distance fields, and validation work both inside Blender and in
standalone Python tests. Blender/Cycles bake entry points (`ready_check`, `bake_geometry_maps`) run inside
Blender's Python environment.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    import bmesh
    import bpy
except ImportError:  # pragma: no cover - pure-Python test mode outside Blender
    bmesh = None
    bpy = None

import numpy as np


class ReadyCheckError(RuntimeError):
    """Raised when a mesh fails Stage 1 (Ready Check) and must return to modelling."""

    def __init__(self, message: str, report: dict[str, Any] | None = None):
        super().__init__(message)
        self.report = report or {}


# ---------------------------------------------------------------------------
# Pure-NumPy helpers (dilation, smoothing, resizing, tangent frames, 3D EDT)
# ---------------------------------------------------------------------------

def bake_padding_px(size: int) -> int:
    """Scale bake dilation with atlas size: at least size // 128, never below 8 px."""
    return max(8, int(size) // 128)


def uv_padding(covered: np.ndarray, rounds: int):
    """One deterministic nearest covered texel for every channel, within a square margin.

    Project horizontally, then compare squared distances in nearby rows. No
    interpolation across adjacent islands, even for tangents and slot IDs.
    Bound temporary arrays by working in strips for large texture atlases.
    """
    mask = np.asarray(covered, dtype=bool)
    h, w = mask.shape
    radius = max(0, min(int(rounds), max(h, w)))
    source = np.arange(h * w, dtype=np.int32).reshape(h, w)
    if radius and mask.any() and not mask.all():
        x = np.arange(w, dtype=np.int32)
        for start in range(0, h, 128):
            stop = min(h, start + 128)
            top, bottom = max(0, start - radius), min(h, stop + radius)
            valid = mask[top:bottom]
            left = np.maximum.accumulate(np.where(valid, x, -w - radius), axis=1)
            right = np.minimum.accumulate(np.where(valid, x, w + radius)[:, ::-1], axis=1)[:, ::-1]
            near = np.where(x - left <= right - x, left, right)
            dx2 = (near - x) ** 2
            best = np.full((stop - start, w), 2 * radius ** 2 + 1, dtype=np.int32)
            for dy in range(-min(radius, h - 1), min(radius, h - 1) + 1):
                lo, hi = max(start, -dy), min(stop, h - dy)
                if lo >= hi:
                    continue
                src = slice(lo + dy - top, hi + dy - top)
                dst = slice(lo - start, hi - start)
                dist = dx2[src] + dy ** 2
                take = (dx2[src] <= radius ** 2) & (dist < best[dst])
                np.copyto(best[dst], dist, where=take)
                rows = np.arange(lo + dy, hi + dy, dtype=np.int32)[:, None]
                np.copyto(source[lo:hi], rows * w + near[src], where=take)

    def pad(field):
        if field.shape[:2] != (h, w):
            raise ValueError("UV channel size differs from the coverage mask")
        return field.reshape((-1, *field.shape[2:]))[source]

    return pad


def dilate_field(arr: np.ndarray, covered: np.ndarray, rounds: int) -> np.ndarray:
    """Dilate a 2D (H, W) or 3D (H, W, C) array outward from `covered` across UV island borders."""
    rounds = int(max(0, rounds))
    if rounds == 0 or covered.all() or not covered.any():
        return arr.copy()
    is_int = np.issubdtype(arr.dtype, np.integer)
    out = arr.copy()
    valid = covered.astype(bool, copy=True)
    if is_int:
        for _ in range(rounds):
            if valid.all():
                break
            p_val = np.pad(out, ((1, 1), (1, 1)), mode="edge")
            p_ok = np.pad(valid, ((1, 1), (1, 1)), mode="constant", constant_values=False)
            need = ~valid
            filled = np.zeros_like(valid)
            new_val = out.copy()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                h, w = valid.shape
                nb_ok = p_ok[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                take = need & (~filled) & nb_ok
                if take.any():
                    new_val[take] = p_val[1 + dy:1 + dy + h, 1 + dx:1 + dx + w][take]
                    filled |= take
            if not filled.any():
                break
            out = new_val
            valid |= filled
        return out

    work = out.astype(np.float32, copy=True)
    is_3d = work.ndim == 3
    for _ in range(rounds):
        if valid.all():
            break
        need = ~valid
        h, w = valid.shape
        if is_3d:
            p_arr = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
            acc = np.zeros_like(work, dtype=np.float32)
        else:
            p_arr = np.pad(work, ((1, 1), (1, 1)), mode="edge")
            acc = np.zeros_like(work, dtype=np.float32)
        p_ok = np.pad(valid, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx, wt in (
            (-1, 0, 2.0), (1, 0, 2.0), (0, -1, 2.0), (0, 1, 2.0),
            (-1, -1, 1.0), (-1, 1, 1.0), (1, -1, 1.0), (1, 1, 1.0),
        ):
            nb_ok = p_ok[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            w_arr = nb_ok.astype(np.float32) * np.float32(wt)
            cnt += w_arr
            if is_3d:
                acc += p_arr[1 + dy:1 + dy + h, 1 + dx:1 + dx + w, :] * w_arr[:, :, None]
            else:
                acc += p_arr[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] * w_arr
        fill = need & (cnt > 0.0)
        if not fill.any():
            break
        if is_3d:
            work[fill] = acc[fill] / cnt[fill, None]
        else:
            work[fill] = acc[fill] / cnt[fill]
        valid |= fill
    return work


def smooth_masked_3x3(arr: np.ndarray, mask: np.ndarray, rounds: int = 2) -> np.ndarray:
    """Masked 3x3 binomial smoothing that never bleeds across UV island boundaries."""
    out = np.asarray(arr, dtype=np.float32).copy()
    m = mask.astype(np.float32)
    is_3d = out.ndim == 3
    for _ in range(int(max(0, rounds))):
        if is_3d:
            pm = np.pad(m, 1, mode="edge")
            p = np.pad(out * m[:, :, None], ((1, 1), (1, 1), (0, 0)), mode="edge")
            num = (
                4.0 * p[1:-1, 1:-1]
                + 2.0 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
                + (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
            )
            den = (
                4.0 * pm[1:-1, 1:-1]
                + 2.0 * (pm[:-2, 1:-1] + pm[2:, 1:-1] + pm[1:-1, :-2] + pm[1:-1, 2:])
                + (pm[:-2, :-2] + pm[:-2, 2:] + pm[2:, :-2] + pm[2:, 2:])
            )
            ok = (m > 0.5) & (den > 1e-6)
            out[ok] = num[ok] / den[ok, None]
        else:
            pm = np.pad(m, 1, mode="edge")
            p = np.pad(out * m, 1, mode="edge")
            num = (
                4.0 * p[1:-1, 1:-1]
                + 2.0 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
                + (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
            )
            den = (
                4.0 * pm[1:-1, 1:-1]
                + 2.0 * (pm[:-2, 1:-1] + pm[2:, 1:-1] + pm[1:-1, :-2] + pm[1:-1, 2:])
                + (pm[:-2, :-2] + pm[:-2, 2:] + pm[2:, :-2] + pm[2:, 2:])
            )
            ok = (m > 0.5) & (den > 1e-6)
            out[ok] = num[ok] / den[ok]
    return out


def resize_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for 2D (H, W) or 3D (H, W, C) float32 arrays."""
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return np.asarray(arr, dtype=np.float32).copy()
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, in_h - 1)
    x0 = np.clip(np.floor(xs).astype(np.int32), 0, in_w - 1)
    y1 = np.clip(y0 + 1, 0, in_h - 1)
    x1 = np.clip(x0 + 1, 0, in_w - 1)
    ty = np.clip(ys - y0, 0.0, 1.0)[:, None]
    tx = np.clip(xs - x0, 0.0, 1.0)[None, :]
    if arr.ndim == 3:
        ty = ty[:, :, None]
        tx = tx[:, :, None]
    src = np.asarray(arr, dtype=np.float32)
    top = src[y0][:, x0] * (1.0 - tx) + src[y0][:, x1] * tx
    bot = src[y1][:, x0] * (1.0 - tx) + src[y1][:, x1] * tx
    return (top * (1.0 - ty) + bot * ty).astype(np.float32)


def _fallback_tangent(n: np.ndarray) -> np.ndarray:
    """Deterministic unit vector orthogonal to unit normal(s) n (..., 3)."""
    up = np.where(np.abs(n[..., 2:3]) < 0.9, np.array([0.0, 0.0, 1.0], np.float32), np.array([1.0, 0.0, 0.0], np.float32))
    t = np.cross(up, n)
    norm = np.linalg.norm(t, axis=-1, keepdims=True)
    return t / np.maximum(norm, 1e-8)


def compute_triangle_tangent_frames(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-triangle-vertex orthonormal (T_ws, B_ws) matching glTF UV tangent space.

    positions: (T, 3, 3), normals: (T, 3, 3), uvs: (T, 3, 2).
    Returns tangent (T, 3, 3) and bitangent (T, 3, 3).
    """
    p0 = positions[:, 0, :]
    e1 = positions[:, 1, :] - p0
    e2 = positions[:, 2, :] - p0
    uv0 = uvs[:, 0, :]
    duv1 = uvs[:, 1, :] - uv0
    duv2 = uvs[:, 2, :] - uv0

    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = np.abs(det) > 1e-12
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)[:, None]

    t_tri = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det
    b_tri = (e2 * duv1[:, 0:1] - e1 * duv2[:, 0:1]) * inv_det

    n_unit = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    t_exp = np.broadcast_to(t_tri[:, None, :], positions.shape).copy()
    b_exp = np.broadcast_to(b_tri[:, None, :], positions.shape).copy()

    # Gram-Schmidt orthogonalize T against vertex normal N
    t_orth = t_exp - n_unit * np.sum(n_unit * t_exp, axis=-1, keepdims=True)
    t_len = np.linalg.norm(t_orth, axis=-1, keepdims=True)
    bad = (t_len < 1e-7) | (~valid[:, None, None])
    fb = _fallback_tangent(n_unit)
    t_unit = np.where(bad, fb, t_orth / np.maximum(t_len, 1e-8))

    # Preserve handedness sign of bitangent (supports mirrored UV islands cleanly)
    cross_nt = np.cross(n_unit, t_unit)
    sign = np.where(np.sum(cross_nt * b_exp, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    sign = np.where(bad, 1.0, sign)
    b_unit = cross_nt * sign
    b_unit = b_unit / np.maximum(np.linalg.norm(b_unit, axis=-1, keepdims=True), 1e-8)
    return t_unit.astype(np.float32), b_unit.astype(np.float32)


# Keep intermediates proportional to a block of pixels, independent of triangle count and atlas size.
_PIXEL_BATCH = 196608


def pixel_batches(faces: slice, sizes: np.ndarray, lower: np.ndarray, width: np.ndarray):
    """Stream (face, x, y) for the inclusive rectangles of a contiguous range of faces."""
    sizes = sizes[faces]
    end = np.cumsum(sizes, dtype=np.int64)
    total = int(end[-1]) if len(end) else 0
    for start in range(0, total, _PIXEL_BATCH):
        stop = min(start + _PIXEL_BATCH, total)
        lo, hi = np.searchsorted(end, [start, stop - 1], side="right")
        counts = sizes[lo:hi + 1].copy()
        counts[0] -= start - (end[lo] - sizes[lo])
        counts[-1] -= end[hi] - stop
        tri = np.repeat(np.arange(lo, hi + 1), counts)
        local = np.arange(start, stop) - (end[tri] - sizes[tri])
        tri += faces.start
        yield tri, lower[tri, 0] + local % width[tri], lower[tri, 1] + local // width[tri]


def _pixel_weights(px, faces, x, y):
    a, b, c = px[faces].transpose(1, 0, 2)
    ax, ay = (a - c).T
    bx, by = (b - c).T
    d = by * ax - bx * ay
    gx = x.astype(np.float32) + np.float32(0.5) - c[:, 0]
    gy = y.astype(np.float32) + np.float32(0.5) - c[:, 1]
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=np.abs(d) >= 1e-10)
    p = (by * gx - bx * gy) * inv
    q = (ax * gy - ay * gx) * inv
    return np.column_stack((p, q, np.float32(1.0) - p - q)), np.abs(d)


def _clamp_weights(weights):
    clipped = np.clip(weights, 0.0, 1.0)
    return clipped / np.maximum(clipped.sum(axis=1, keepdims=True), 1e-8)


def _uv_owners(px: np.ndarray, size: int):
    """A point on a triangle always wins over an extrapolated border pixel, even across batches."""
    lower = np.clip(np.floor(px.min(axis=1)), 0, size).astype(np.int64)
    upper = np.clip(np.ceil(px.max(axis=1)), -1, size - 1).astype(np.int64)
    width, height = (upper - lower + 1).T
    count = width * height
    a, b, c = px.transpose(1, 0, 2)
    area = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) - (b[:, 0] - c[:, 0]) * (a[:, 1] - c[:, 1])
    count[np.abs(area) < 1e-10] = 0
    hits = np.zeros(size * size, np.int32)
    owner = np.full(size * size, -1, np.int32)
    distance = np.full(size * size, np.inf, np.float32)
    for face, x, y in pixel_batches(slice(0, len(count)), count, lower, width):
        weights, area = _pixel_weights(px, face, x, y)
        least = weights.min(axis=1)
        slack = np.float32(-0.55) / np.maximum(1.0, np.sqrt(area))
        use = (area >= 1e-10) & (least >= slack)
        ids = (y * size + x)[use]
        face = face[use]
        outside = least[use] < 0.0
        np.add.at(hits, ids[~outside], 1)
        # Use the actual clamped sample to resolve competing border extensions.
        score = np.full(len(face), -1.0, np.float32)
        if outside.any():
            w = _clamp_weights(weights[use][outside])
            actual = np.einsum("ni,nij->nj", w, px[face[outside]])
            target = np.column_stack((x[use][outside], y[use][outside])).astype(np.float32) + 0.5
            score[outside] = np.sum((actual - target) ** 2, axis=1)
        np.minimum.at(distance, ids, score)
        # Batches traverse triangles in source order. Preserve the last source on exact ties.
        best = score == distance[ids]
        np.maximum.at(owner, ids[best], face[best])
    return owner.reshape(size, size), hits.reshape(size, size)


def _sample_fields(px: np.ndarray, owner: np.ndarray):
    """Re-evaluate barycentrics only for accepted samples. No full-size weight arrays are needed."""
    for start in range(0, owner.size, _PIXEL_BATCH):
        indices = np.flatnonzero(owner.ravel()[start:start + _PIXEL_BATCH] >= 0) + start
        if len(indices):
            y, x = np.divmod(indices, owner.shape[1])
            face = owner[y, x]
            weights, _ = _pixel_weights(px, face, x, y)
            yield y, x, face, _clamp_weights(weights)


def rasterize_geometry(
    all_uv: np.ndarray,
    all_pos: np.ndarray,
    all_nor: np.ndarray,
    all_tan: np.ndarray,
    all_bitan: np.ndarray,
    all_curv: np.ndarray,
    all_hard: np.ndarray,
    all_part: np.ndarray,
    all_slot: np.ndarray,
    size: int,
    *,
    all_edge_curv: np.ndarray | None = None,
    edge_band_m: float = 0.04,
) -> dict[str, np.ndarray]:
    """Rasterize triangle mesh geometry attributes into UV space (size x size).

    Row 0 corresponds to V=0 (Blender image bottom-up pixel layout, matching `Image.pixels`).
    When `all_edge_curv` (T, 3) is given, it holds signed dihedral sharpness for edges opposite
    vertices (0, 1, 2) of each triangle, producing crisp metric edge-width curvature even on
    low-poly flat-sided boxes.
    """
    sz = int(size)
    px = np.asarray(all_uv, dtype=np.float32).reshape(-1, 3, 2) * np.float32(sz)
    if not np.all(np.isfinite(px)):
        raise ValueError("UV coordinates must be finite")
    part_map, overlap_count = _uv_owners(px, sz)
    pos_map = np.zeros((sz, sz, 3), np.float32)
    nor_map = np.zeros_like(pos_map)
    tan_map = np.zeros_like(pos_map)
    bit_map = np.zeros_like(pos_map)
    curv_map = np.zeros((sz, sz), np.float32)
    hard_map = np.zeros_like(curv_map)
    slot_map = np.full((sz, sz), -1, np.int32)
    inv_band = np.float32(1.0 / max(float(edge_band_m), 1e-4))

    # Reuse the owner buffer for part IDs once a tile has been sampled.
    for iy, ix, face, weights in _sample_fields(px, part_map):
        pt = all_pos[face]
        pos_map[iy, ix] = np.einsum("ni,nij->nj", weights, pt)
        n = np.einsum("ni,nij->nj", weights, all_nor[face])
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        nor_map[iy, ix] = n
        tangent = np.einsum("ni,nij->nj", weights, all_tan[face])
        tangent -= n * np.sum(n * tangent, axis=-1, keepdims=True)
        length = np.linalg.norm(tangent, axis=-1, keepdims=True)
        tangent = np.where(length < 1e-6, _fallback_tangent(n), tangent / np.maximum(length, 1e-8))
        tan_map[iy, ix] = tangent
        bitangent = np.cross(n, tangent)
        original = np.einsum("ni,nij->nj", weights, all_bitan[face])
        sign = np.where(np.sum(bitangent * original, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
        bit_map[iy, ix] = bitangent * sign / np.maximum(np.linalg.norm(bitangent, axis=-1, keepdims=True), 1e-8)

        curvature = np.einsum("ni,ni->n", weights, all_curv[face])
        hard = np.einsum("ni,ni->n", weights, all_hard[face])
        if all_edge_curv is not None:
            # Distance from this point to each triangle edge is its barycentric
            # weight times the corresponding altitude, in metres.
            a, b, c = pt.transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
            sharp = all_edge_curv[face]
            for k, side in enumerate((c - b, a - c, b - a)):
                edge = sharp[:, k]
                if not (np.abs(edge) > 1e-4).any():
                    continue
                height = area / np.maximum(np.linalg.norm(side, axis=1), 1e-8)
                band = np.clip(1.0 - weights[:, k] * height * inv_band, 0.0, 1.0)
                band = band * band * (3.0 - 2.0 * band)
                value = np.where(np.abs(edge) > 1e-4, edge * band, 0.0)
                curvature = np.where(np.abs(value) > np.abs(curvature), value, curvature)
                sharpness = np.where(np.abs(edge) > 1e-4, np.minimum(np.abs(edge) * 1.5, 1.0), 0.0)
                hard = np.maximum(hard, sharpness * band)
        curv_map[iy, ix] = curvature
        hard_map[iy, ix] = hard
        part_map[iy, ix] = all_part[face]
        slot_map[iy, ix] = all_slot[face]
    covered = part_map >= 0

    return {
        "covered": covered,
        "overlap_count": overlap_count,
        "position_ws": pos_map,
        "normal_ws": nor_map,
        "tangent_ws": tan_map,
        "bitangent_ws": bit_map,
        "curvature": np.clip(curv_map, -1.0, 1.0),
        "hard_edge": np.clip(hard_map, 0.0, 1.0),
        "part_id": part_map,
        "slot_id": slot_map,
    }


def compute_part_principal_axes(
    all_pos: np.ndarray,
    all_part: np.ndarray,
    part_names: list[str],
) -> dict[int, dict[str, Any]]:
    """Compute per-part area-weighted principal axes (u_axis=longest, v_axis=mid, w_axis=shortest).

    Axes close to world cardinal directions (within ~15 deg) snap cleanly to world X/Y/Z so
    hard-surface panels, planks, and stripes align predictably with orthogonal geometry.
    """
    cardinals = np.eye(3, dtype=np.float64)
    out: dict[int, dict[str, Any]] = {}
    if len(all_pos) == 0:
        return out

    tri_areas = 0.5 * np.linalg.norm(
        np.cross(all_pos[:, 1] - all_pos[:, 0], all_pos[:, 2] - all_pos[:, 0]), axis=1
    ).astype(np.float64)
    tri_centers = all_pos.mean(axis=1).astype(np.float64)

    for pid, name in enumerate(part_names):
        sel = all_part == pid
        if not sel.any():
            out[pid] = {
                "name": name,
                "centroid": [0.0, 0.0, 0.0],
                "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "frame_axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "local_min": [0.0, 0.0, 0.0],
                "local_max": [1.0, 1.0, 1.0],
                "local_span": [1.0, 1.0, 1.0],
                "frame_min": [0.0, 0.0, 0.0],
                "frame_max": [1.0, 1.0, 1.0],
                "frame_span": [1.0, 1.0, 1.0],
                "world_min": [0.0, 0.0, 0.0],
                "world_max": [1.0, 1.0, 1.0],
            }
            continue
        tris = all_pos[sel].astype(np.float64)
        pts = tris.reshape(-1, 3)
        w = np.maximum(tri_areas[sel], 1e-9)
        c = tri_centers[sel]
        w_sum = max(float(w.sum()), 1e-9)
        centroid = (c * w[:, None]).sum(axis=0) / w_sum
        # Exact triangulation-independent second moment over triangle surfaces via
        # 3-point edge-midpoint Gauss quadrature (exact for all quadratic polynomials).
        m0 = 0.5 * (tris[:, 0] + tris[:, 1]) - centroid
        m1 = 0.5 * (tris[:, 1] + tris[:, 2]) - centroid
        m2 = 0.5 * (tris[:, 2] + tris[:, 0]) - centroid
        w3 = (w / 3.0)[:, None]
        cov = ((m0 * w3).T @ m0 + (m1 * w3).T @ m1 + (m2 * w3).T @ m2) / w_sum
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        axes = [eigvecs[:, idx].copy() for idx in order]
        evals_sorted = [float(eigvals[idx]) for idx in order]

        # Snap near-cardinal axes cleanly while maintaining right-handed orthonormality
        snapped: list[np.ndarray] = []
        used_card: set[int] = set()
        for ax in axes:
            ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
            dots = np.abs(cardinals @ ax)
            best_c = int(np.argmax(dots))
            if dots[best_c] >= math.cos(math.radians(15.0)) and best_c not in used_card:
                cand = cardinals[best_c].copy()
                if float(cand @ ax) < 0.0:
                    cand = -cand
                used_card.add(best_c)
                snapped.append(cand)
            else:
                snapped.append(ax)

        # Deterministic tie-breaking for near-degenerate eigenvalues (e.g. near-square panels):
        # prefer world X (+width) > Z (+up) > Y (+depth) so "along_long_axis" is reproducible.
        def _card_prio(vec: np.ndarray) -> int:
            dom = int(np.argmax(np.abs(vec)))
            return {0: 0, 2: 1, 1: 2}[dom]

        for a_i, b_i in ((0, 1), (1, 2), (0, 1)):
            ea, eb = max(evals_sorted[a_i], 0.0), max(evals_sorted[b_i], 0.0)
            if ea > 1e-9 and abs(ea - eb) <= 0.05 * max(ea, eb):
                if _card_prio(snapped[b_i]) < _card_prio(snapped[a_i]):
                    snapped[a_i], snapped[b_i] = snapped[b_i], snapped[a_i]
                    evals_sorted[a_i], evals_sorted[b_i] = evals_sorted[b_i], evals_sorted[a_i]

        # Orthonormalize (u, v, w) with canonical positive sign preference
        u = snapped[0] / max(float(np.linalg.norm(snapped[0])), 1e-9)
        v = snapped[1] - u * float(u @ snapped[1])
        if float(np.linalg.norm(v)) < 1e-6:
            v = _fallback_tangent(u.astype(np.float32)).astype(np.float64)
        else:
            v = v / float(np.linalg.norm(v))
        w_ax = np.cross(u, v)
        w_ax = w_ax / max(float(np.linalg.norm(w_ax)), 1e-9)

        # Canonicalize axis signs deterministically so symmetric parts match
        for idx, ax in enumerate((u, v)):
            dom = int(np.argmax(np.abs(ax)))
            if ax[dom] < 0.0:
                ax[:] = -ax
        w_ax = np.cross(u, v)
        w_ax = w_ax / max(float(np.linalg.norm(w_ax)), 1e-9)

        basis = np.stack([u, v, w_ax], axis=0)  # (3, 3) rows = u, v, w
        rel = (pts - centroid) @ basis.T
        lmin = rel.min(axis=0)
        lmax = rel.max(axis=0)
        lspan = np.maximum(lmax - lmin, 1e-5)

        frame_basis = np.eye(3, dtype=np.float64)
        frel = (pts - centroid) @ frame_basis.T
        fmin = frel.min(axis=0)
        fmax = frel.max(axis=0)
        fspan = np.maximum(fmax - fmin, 1e-5)
        out[pid] = {
            "name": name,
            "centroid": [float(x) for x in centroid],
            "axes": [[float(x) for x in row] for row in basis],
            "frame_axes": [[float(x) for x in row] for row in frame_basis],
            "local_min": [float(x) for x in lmin],
            "local_max": [float(x) for x in lmax],
            "local_span": [float(x) for x in lspan],
            "frame_min": [float(x) for x in fmin],
            "frame_max": [float(x) for x in fmax],
            "frame_span": [float(x) for x in fspan],
            "world_min": [float(x) for x in pts.min(axis=0)],
            "world_max": [float(x) for x in pts.max(axis=0)],
        }
    return out


# ---------------------------------------------------------------------------
# Exact 3D Euclidean Distance Transform for material-proximity masks
# ---------------------------------------------------------------------------

def _edt_1d_squared(f: np.ndarray) -> np.ndarray:
    """Felzenszwalb-Huttenlocher exact 1D squared distance transform along axis 0.

    f: (N, M) float32 array of initial squared distances (0 at seeds, INF elsewhere).
    Vectorized across all M columns simultaneously.
    """
    n = f.shape[0]
    if n <= 1:
        return f.copy()
    idx = np.arange(n, dtype=np.float32)
    # Vectorized exact O(N^2) for small N (<= 64): for N=64, 64x64 broadcasting takes < 1 ms!
    diff = idx[:, None] - idx[None, :]  # (N, N)
    d2 = diff * diff  # (N, N)
    # Process columns in chunks to bound peak RAM
    m = f.shape[1]
    out = np.empty_like(f, dtype=np.float32)
    chunk = 1024
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        # (N_out, N_in, chunk) -> min over N_in
        out[:, s:e] = np.min(f[None, :, s:e] + d2[:, :, None], axis=1)
    return out


def proximity_span(longest: float) -> float:
    """Metres from the target surface at which the normalized proximity field reaches zero."""
    return float(np.clip(0.22 * longest, 0.10, 1.8))


def proximity_sources(objects, part_tags, near_parts):
    """Use exact IDs. A tag declared for one material slot applies only to that slot's faces."""
    import studio_materials

    meshes = [ob for ob in objects if ob.type == "MESH"]
    domains = studio_materials.surface_domains(meshes)
    domains.update({ob.name: (ob, None) for ob in meshes})
    sources = {}
    for part in sorted(near_parts or ()):
        if part not in domains:
            raise ValueError(f"Unknown near_part ID {part!r}. Available IDs: {sorted(domains)}.")
        sources[("part", part)] = [domains[part]]
    for key, tags in (part_tags or {}).items():
        if key not in domains:
            raise ValueError(f"Unknown tagged surface {key!r}. Available IDs: {sorted(domains)}.")
        for tag in sorted(tags):
            sources.setdefault(("tag", tag), []).append(domains[key])
    return sources


def compute_material_proximity(
    position_ws: np.ndarray,
    covered: np.ndarray,
    target_positions_ws: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    falloff: float,
    grid_res: int = 48,
) -> np.ndarray:
    """Compute a seamless 3D proximity field in [0, 1] to a target point cloud.

    Uses an exact 3D Euclidean Distance Transform on a `grid_res^3` bounding-box grid and
    trilinearly samples at `position_ws` so proximity masks have zero UV seams.
    """
    h, w = covered.shape
    if target_positions_ws is None or len(target_positions_ws) == 0 or not covered.any():
        return np.zeros((h, w), dtype=np.float32)

    bmin = np.asarray(bbox_min, dtype=np.float32)
    bmax = np.asarray(bbox_max, dtype=np.float32)
    span = np.maximum(bmax - bmin, 1e-4)
    longest = float(span.max())
    pad = np.float32(max(0.05 * longest, float(falloff) * 0.25))
    gmin = bmin - pad
    gmax = bmax + pad
    gspan = np.maximum(gmax - gmin, 1e-4)
    n = int(max(16, min(64, grid_res)))
    step = gspan / np.float32(n - 1)

    # Voxelize target points into 3D grid
    pts = np.asarray(target_positions_ws, dtype=np.float32).reshape(-1, 3)
    coords = np.rint((pts - gmin) / step).astype(np.int32)
    coords = np.clip(coords, 0, n - 1)

    big = np.float32(1e12)
    grid = np.full((n, n, n), big, dtype=np.float32)
    grid[coords[:, 0], coords[:, 1], coords[:, 2]] = np.float32(0.0)

    # Anisotropic separable exact squared Euclidean distance transform
    # Pass X (axis 0), scaled by step[0]^2
    gx = _edt_1d_squared((grid / np.maximum(step[0] * step[0], 1e-12)).reshape(n, n * n)).reshape(n, n, n) * (step[0] * step[0])
    # Pass Y (axis 1)
    gy_in = np.transpose(gx, (1, 0, 2)).reshape(n, n * n)
    gy = _edt_1d_squared(gy_in / np.maximum(step[1] * step[1], 1e-12)).reshape(n, n, n) * (step[1] * step[1])
    gy = np.transpose(gy, (1, 0, 2))
    # Pass Z (axis 2)
    gz_in = np.transpose(gy, (2, 0, 1)).reshape(n, n * n)
    gz = _edt_1d_squared(gz_in / np.maximum(step[2] * step[2], 1e-12)).reshape(n, n, n) * (step[2] * step[2])
    dist_grid = np.sqrt(np.maximum(np.transpose(gz, (1, 2, 0)), 0.0)).astype(np.float32)

    # Trilinearly sample distance at every covered texel's 3D world position
    out = np.zeros((h, w), dtype=np.float32)
    p = position_ws[covered]
    fc = np.clip((p - gmin) / step, 0.0, float(n - 1) - 1e-5)
    i0 = np.floor(fc).astype(np.int32)
    i1 = np.minimum(i0 + 1, n - 1)
    f = fc - i0
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

    c000 = dist_grid[i0[:, 0], i0[:, 1], i0[:, 2]]
    c100 = dist_grid[i1[:, 0], i0[:, 1], i0[:, 2]]
    c010 = dist_grid[i0[:, 0], i1[:, 1], i0[:, 2]]
    c110 = dist_grid[i1[:, 0], i1[:, 1], i0[:, 2]]
    c001 = dist_grid[i0[:, 0], i0[:, 1], i1[:, 2]]
    c101 = dist_grid[i1[:, 0], i0[:, 1], i1[:, 2]]
    c011 = dist_grid[i0[:, 0], i1[:, 1], i1[:, 2]]
    c111 = dist_grid[i1[:, 0], i1[:, 1], i1[:, 2]]

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    dist = c0 * (1.0 - fz) + c1 * fz

    eff_falloff = max(float(falloff), 1e-4)
    t = np.clip(1.0 - dist / eff_falloff, 0.0, 1.0)
    # Smoothstep falloff for the proximity mask
    prox = t * t * (3.0 - 2.0 * t)
    out[covered] = prox.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Bake validation
# ---------------------------------------------------------------------------

def validate_bakes(bakes: dict[str, Any]) -> dict[str, Any]:
    """Validate that every covered texel of Stage 2 bakes is finite and in range."""
    covered = bakes.get("covered")
    errors: list[str] = []
    if covered is None or not isinstance(covered, np.ndarray) or covered.ndim != 2:
        return {"passed": False, "errors": ["Missing 2D boolean covered mask"]}
    if not covered.any():
        return {"passed": False, "errors": ["Zero covered UV texels"]}

    required_2d = ("ao", "curvature", "thickness", "part_id")
    required_3d = ("position_ws", "normal_ws", "tangent_ws", "bitangent_ws", "tangent_normal")
    for k in required_2d:
        arr = bakes.get(k)
        if arr is None or arr.shape != covered.shape:
            errors.append(f"Missing or mismatched shape for bake '{k}'")
            continue
        vals = arr[covered]
        if not np.all(np.isfinite(vals)):
            errors.append(f"Non-finite values in bake '{k}'")
    for k in required_3d:
        arr = bakes.get(k)
        if arr is None or arr.shape != (covered.shape[0], covered.shape[1], 3):
            errors.append(f"Missing or mismatched shape for bake '{k}'")
            continue
        vals = arr[covered]
        if not np.all(np.isfinite(vals)):
            errors.append(f"Non-finite values in bake '{k}'")

    if "ao" in bakes and not errors:
        ao = bakes["ao"][covered]
        if float(ao.min()) < -1e-3 or float(ao.max()) > 1.0 + 1e-3:
            errors.append(f"AO out of [0, 1]: [{ao.min():.3f}, {ao.max():.3f}]")
    if "curvature" in bakes and not errors:
        curv = bakes["curvature"][covered]
        if float(curv.min()) < -1.0 - 1e-3 or float(curv.max()) > 1.0 + 1e-3:
            errors.append(f"Curvature out of [-1, 1]: [{curv.min():.3f}, {curv.max():.3f}]")
    if "thickness" in bakes and not errors:
        thk = bakes["thickness"][covered]
        if float(thk.min()) < -1e-3 or float(thk.max()) > 1.0 + 1e-3:
            errors.append(f"Thickness out of [0, 1]: [{thk.min():.3f}, {thk.max():.3f}]")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "coveredTexels": int(covered.sum()),
        "coverageRatio": round(float(covered.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Blender Stage 1 (Ready Check) & Stage 2 (Geometry Bakes)
# ---------------------------------------------------------------------------

def _mesh_vertex_curvature(
    objects,
    crease_deg: float = 28.0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Compute smooth vertex curvature (for curved surfaces), hard-edge mask, and per-triangle
    creased-edge signed sharpness (for crisp metric edge wear on low-poly flat faces).

    Returns (per_smooth_curv, per_hard, per_edge_curv), each (T, 3) float32 per object.
    """
    per_curv: list[np.ndarray] = []
    per_hard: list[np.ndarray] = []
    per_edge_curv: list[np.ndarray] = []
    crease_rad = math.radians(crease_deg)
    edge_sharp_rad = math.radians(15.0)
    for ob in objects:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        n_v = len(bm.verts)
        smooth_acc = np.zeros(n_v, np.float32)
        smooth_wgt = np.zeros(n_v, np.float32)
        hard_v = np.zeros(n_v, np.float32)
        edge_signed: dict[tuple[int, int], float] = {}
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces
            n0, n1 = f0.normal, f1.normal
            dot = max(-1.0, min(1.0, float(n0.dot(n1))))
            ang = math.acos(dot)
            elen = max(float(e.calc_length()), 1e-6)
            v0, v1 = e.verts[0].index, e.verts[1].index
            if ang < 1e-4:
                # Flat coplanar interior edge dilutes smooth vertex curvature on flat regions
                smooth_wgt[v0] += elen
                smooth_wgt[v1] += elen
                continue
            c0 = f0.calc_center_median()
            c1 = f1.calc_center_median()
            sign = 1.0 if float((c1 - c0).dot(n0)) < 0.0 else -1.0
            key = (v0, v1) if v0 < v1 else (v1, v0)
            if ang >= edge_sharp_rad:
                # Sharp / bevel edge: handled crisply by metric edge-band during rasterization
                sharp_val = float(np.clip(sign * (ang / (0.5 * math.pi)), -1.0, 1.0))
                edge_signed[key] = sharp_val
                # Do NOT bleed sharp/bevel corner curvature across adjacent large flat faces
                smooth_wgt[v0] += elen * 2.0
                smooth_wgt[v1] += elen * 2.0
                if ang >= crease_rad:
                    strength = min(1.0, (ang - crease_rad) / math.radians(20.0))
                    if strength > hard_v[v0]:
                        hard_v[v0] = strength
                    if strength > hard_v[v1]:
                        hard_v[v1] = strength
            else:
                # Smoothly curved surface edge: accumulate into smooth vertex curvature
                val = sign * (ang / math.pi) * elen
                smooth_acc[v0] += val
                smooth_wgt[v0] += elen
                smooth_acc[v1] += val
                smooth_wgt[v1] += elen
        # Zero out smooth curvature on faces that are strictly flat relative to all their non-sharp neighbors
        face_flat = np.ones(len(bm.faces), dtype=bool)
        for f in bm.faces:
            for e in f.edges:
                if len(e.link_faces) == 2:
                    f0, f1 = e.link_faces
                    dot = max(-1.0, min(1.0, float(f0.normal.dot(f1.normal))))
                    ang = math.acos(dot)
                    if 1e-4 <= ang < edge_sharp_rad:
                        face_flat[f.index] = False
                        break
        bm.free()
        v_curv = np.where(smooth_wgt > 1e-9, smooth_acc / np.maximum(smooth_wgt, 1e-9), 0.0)
        v_curv = np.clip(v_curv * 4.0, -1.0, 1.0).astype(np.float32)

        me.calc_loop_triangles()
        count = len(me.loop_triangles)
        verts = np.empty(count * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", verts)
        poly_idx = np.empty(count, np.int32)
        me.loop_triangles.foreach_get("polygon_index", poly_idx)
        v_tri = verts.reshape(-1, 3)
        tri_curv = v_curv[v_tri].copy()
        # Flat faces (like box sides or cylinder caps) carry zero smooth interior curvature;
        # their creased/bevelled perimeter edges still light up via `edge_signed` metric bands!
        if len(face_flat) == len(me.polygons):
            is_flat_tri = face_flat[poly_idx]
            tri_curv[is_flat_tri] = 0.0
        per_curv.append(tri_curv)
        # Keep hard_v only on vertices that aren't purely coarse-box corners (edge_curv handles flat faces cleanly)
        per_hard.append(np.zeros((count, 3), dtype=np.float32))
        e_arr = np.zeros((count, 3), dtype=np.float32)
        if edge_signed:
            for ti in range(count):
                i0, i1, i2 = int(v_tri[ti, 0]), int(v_tri[ti, 1]), int(v_tri[ti, 2])
                # Edge opposite vertex 0 is (i1, i2), opposite 1 is (i2, i0), opposite 2 is (i0, i1)
                k0 = (i1, i2) if i1 < i2 else (i2, i1)
                k1 = (i0, i2) if i0 < i2 else (i2, i0)
                k2 = (i0, i1) if i0 < i1 else (i1, i0)
                e_arr[ti, 0] = edge_signed.get(k0, 0.0)
                e_arr[ti, 1] = edge_signed.get(k1, 0.0)
                e_arr[ti, 2] = edge_signed.get(k2, 0.0)
        per_edge_curv.append(e_arr)
    return per_curv, per_hard, per_edge_curv


def _discover_copy_groups(objects):
    """Identify mirror/array copy groups sharing canonical UVs."""
    by_name = {ob.name: ob for ob in objects}
    copy_groups: list[tuple[Any, list[tuple[Any, np.ndarray]]]] = []
    shared_copies: set[str] = set()
    grouped_srcs: dict[str, list[tuple[Any, np.ndarray]]] = {}
    for ob in objects:
        src_name = ob.get("studio_copy_source")
        mat_json = ob.get("studio_copy_matrix")
        if src_name and mat_json and src_name in by_name and src_name != ob.name:
            m = np.asarray(json.loads(str(mat_json)), dtype=np.float64)
            if m.shape != (4, 4):
                raise ValueError(f"studio_copy_matrix on {ob.name!r} must be 4x4, got shape {m.shape}")
            grouped_srcs.setdefault(str(src_name), []).append((ob, m))
            shared_copies.add(ob.name)
    for src_name, copies in grouped_srcs.items():
        copy_groups.append((by_name[src_name], copies))
    canonical = [ob for ob in objects if ob.name not in shared_copies]
    return canonical, copy_groups, shared_copies


def _choose_atlas_size_for_area(
    area_m2: float,
    texel_density: float,
    tex_max: int,
    *,
    min_size: int = 512,
    packing_eff: float = 0.72,
) -> int:
    """Pick smallest power-of-two atlas size meeting budgeted texel density."""
    needed = math.sqrt(max(area_m2, 1e-6) / max(packing_eff, 0.25)) * float(texel_density)
    size = int(min_size)
    while size < needed and size < int(tex_max):
        size *= 2
    return int(min(max(size, min_size), int(tex_max)))


def ready_check(
    objects,
    *,
    budget: dict[str, Any] | None = None,
    auto_unwrap: bool = True,
    crease_deg: float = 43.0,
    min_scale_m: float = 0.01,
    max_scale_m: float = 100.0,
    max_overlap_pct: float = 2.0,
    strict: bool = False,
) -> dict[str, Any]:
    """Stage 1 Ready Check: verify named parts, scale, non-overlapping UVs, and budgeted texel density.

    When `auto_unwrap=True`, runs `studio_uv` to produce clean non-overlapping UVs and partitions
    into 1..4 texture sets when needed to hit the delivery texel density budget.
    """
    import studio_uv

    blockers: list[str] = []
    uv_blockers: list[str] = []
    warnings: list[str] = []
    mesh_objs = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not mesh_objs:
        rep = {"passed": False, "blockers": ["No non-empty mesh parts found"], "warnings": [], "parts": []}
        if strict:
            raise ReadyCheckError(rep["blockers"][0], rep)
        return rep

    # Check unique, non-empty names
    seen_names: set[str] = set()
    part_names: list[str] = []
    for ob in mesh_objs:
        nm = (ob.name or "").strip()
        if not nm:
            blockers.append("Unnamed mesh part")
        elif nm in seen_names:
            warnings.append(f"Duplicate mesh name '{nm}'")
        seen_names.add(nm)
        part_names.append(nm)

    # Measure world bounding box & total surface area
    all_pts = []
    part_metrics: list[dict[str, Any]] = []
    for idx, ob in enumerate(mesh_objs):
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        world = np.asarray(ob.matrix_world, np.float32)
        wco = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        all_pts.append(wco)
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        p3 = wco[tris].reshape(-1, 3, 3)
        areas = 0.5 * np.linalg.norm(np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0]), axis=1)
        part_metrics.append({
            "index": idx,
            "name": ob.name,
            "area": float(areas.sum()),
            "center": wco.mean(axis=0).tolist(),
        })

    pts_stack = np.vstack(all_pts)
    bmin = pts_stack.min(axis=0)
    bmax = pts_stack.max(axis=0)
    dims = bmax - bmin
    longest = float(dims.max())
    if longest < min_scale_m or longest > max_scale_m:
        blockers.append(f"Mesh scale {longest:.4f} m outside sane range [{min_scale_m}, {max_scale_m}] m")

    texel_density = float((budget or {}).get("texelDensity") or 1024.0)
    tex_max = int((budget or {}).get("texMax") or 2048)
    explicit_size = (budget or {}).get("atlasSize")
    canonical, copy_groups, shared_copies = _discover_copy_groups(mesh_objs)
    canonical_area = sum(m["area"] for m in part_metrics if m["name"] not in shared_copies)

    n_sets = studio_uv.choose_texture_set_count(
        canonical_area,
        texel_density,
        budget_texel_density=texel_density,
        budget_tex_max=tex_max,
        max_sets=4,
    ) if explicit_size is None else 1

    # Partition canonical objects into texture sets
    if n_sets > 1 and len(canonical) >= n_sets:
        canon_metrics = [m for m in part_metrics if m["name"] not in shared_copies]
        groups_idx = studio_uv.partition_parts_into_sets(canon_metrics, n_sets)
        set_canon_objs = [[mesh_objs[i] for i in g] for g in groups_idx if g]
    else:
        set_canon_objs = [canonical]

    # Attach each shared copy to the texture set of its source
    copy_by_src: dict[str, list[tuple[Any, np.ndarray]]] = {src.name: cps for src, cps in copy_groups}
    texture_sets: list[dict[str, Any]] = []
    for si, c_objs in enumerate(set_canon_objs):
        s_copies: list[Any] = []
        s_copy_pairs: list[tuple[Any, list[tuple[Any, np.ndarray]]]] = []
        for cob in c_objs:
            if cob.name in copy_by_src:
                s_copy_pairs.append((cob, copy_by_src[cob.name]))
                s_copies.extend([cp for cp, _ in copy_by_src[cob.name]])
        set_area = sum(m["area"] for m in part_metrics if m["name"] in {o.name for o in c_objs})
        atlas_size = int(explicit_size) if explicit_size else _choose_atlas_size_for_area(set_area, texel_density, tex_max)

        if auto_unwrap:
            for cob in c_objs:
                if cob.get("studio_array_groups"):
                    cob["studio_array_shared"] = True
            studio_uv.unwrap_objects(
                c_objs,
                crease_deg=crease_deg,
                atlas_size=atlas_size,
                margin_px=studio_uv.uv_margin_px(atlas_size, min_bake_pad=True),
            )
            for cob in c_objs:
                arr_json = cob.get("studio_array_groups")
                if arr_json:
                    studio_uv.transfer_array_uvs(cob, json.loads(str(arr_json)))
            failed_copies = []
            for src_ob, cps in s_copy_pairs:
                # Measure canonical source UV area to detect seam-straddling stretched transfers
                src_me = src_ob.data
                src_me.calc_loop_triangles()
                scnt = len(src_me.loop_triangles)
                src_uv_area = 0.0
                if scnt > 0 and src_me.uv_layers.active:
                    slp = np.empty(scnt * 3, np.int32)
                    src_me.loop_triangles.foreach_get("loops", slp)
                    suv = np.empty(len(src_me.loops) * 2, np.float32)
                    src_me.uv_layers.active.data.foreach_get("uv", suv)
                    su3 = suv.reshape(-1, 2)[slp].reshape(-1, 3, 2)
                    se1, se2 = su3[:, 1] - su3[:, 0], su3[:, 2] - su3[:, 0]
                    src_uv_area = float((0.5 * np.abs(se1[:, 0] * se2[:, 1] - se1[:, 1] * se2[:, 0])).sum())
                for dst_ob, xf in cps:
                    ok_xfer = bool(studio_uv.transfer_shared_uvs(src_ob, dst_ob, xf))
                    if ok_xfer and src_uv_area > 1e-8 and dst_ob.data.uv_layers.active:
                        dme = dst_ob.data
                        dme.calc_loop_triangles()
                        dcnt = len(dme.loop_triangles)
                        if dcnt > 0:
                            dlp = np.empty(dcnt * 3, np.int32)
                            dme.loop_triangles.foreach_get("loops", dlp)
                            duv = np.empty(len(dme.loops) * 2, np.float32)
                            dme.uv_layers.active.data.foreach_get("uv", duv)
                            du3 = duv.reshape(-1, 2)[dlp].reshape(-1, 3, 2)
                            de1, de2 = du3[:, 1] - du3[:, 0], du3[:, 2] - du3[:, 0]
                            dst_uv_area = float((0.5 * np.abs(de1[:, 0] * de2[:, 1] - de1[:, 1] * de2[:, 0])).sum())
                            if dst_uv_area > src_uv_area * 1.15:
                                ok_xfer = False
                    if not ok_xfer:
                        failed_copies.append(dst_ob)
            if failed_copies:
                # Re-unwrap all objects of this set together so failed copies get clean non-overlapping UVs
                c_objs = [*c_objs, *failed_copies]
                s_copies = [cp for cp in s_copies if cp not in failed_copies]
                studio_uv.unwrap_objects(
                    c_objs,
                    crease_deg=crease_deg,
                    atlas_size=atlas_size,
                    margin_px=studio_uv.uv_margin_px(atlas_size, min_bake_pad=True),
                )
                for src_ob, cps in s_copy_pairs:
                    for dst_ob, xf in cps:
                        if dst_ob not in failed_copies:
                            studio_uv.transfer_shared_uvs(src_ob, dst_ob, xf)

        # Verify UVs on canonical objects of this set
        zero_uv_tris = 0
        out_of_bounds_uvs = 0
        total_uv_area = 0.0
        total_3d_area = 0.0
        check_uvs = []
        for cob in c_objs:
            me = cob.data
            if not me.uv_layers.active:
                uv_blockers.append(f"Part '{cob.name}' has no active UV layer")
                continue
            me.calc_loop_triangles()
            cnt = len(me.loop_triangles)
            if cnt == 0:
                continue
            loops = np.empty(cnt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", loops)
            verts = np.empty(cnt * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", verts)
            uv = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers.active.data.foreach_get("uv", uv)
            uv_tri = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2)

            # Skip duplicated array slices from overlap verification
            if cob.get("studio_array_shared") and "studio_array_copy" in me.attributes:
                poly_idx = np.empty(cnt, np.int32)
                me.loop_triangles.foreach_get("polygon_index", poly_idx)
                arr_vals = np.empty(len(me.polygons), np.int32)
                me.attributes["studio_array_copy"].data.foreach_get("value", arr_vals)
                keep = arr_vals[poly_idx] <= 0
                uv_tri_check = uv_tri[keep]
            else:
                uv_tri_check = uv_tri

            if (uv_tri_check < -1e-3).any() or (uv_tri_check > 1.0 + 1e-3).any():
                out_of_bounds_uvs += 1
            e1 = uv_tri_check[:, 1] - uv_tri_check[:, 0]
            e2 = uv_tri_check[:, 2] - uv_tri_check[:, 0]
            uv_areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
            zero_uv_tris += int((uv_areas < 1e-11).sum())
            total_uv_area += float(uv_areas.sum())
            check_uvs.append(uv_tri_check)

            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            world = np.asarray(cob.matrix_world, np.float32)
            wco = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
            p3 = wco[verts].reshape(-1, 3, 3)
            a3 = 0.5 * np.linalg.norm(np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0]), axis=1)
            if cob.get("studio_array_shared") and "studio_array_copy" in me.attributes:
                total_3d_area += float(a3[keep].sum())
            else:
                total_3d_area += float(a3.sum())

        # Quick overlap check at 256x256
        overlap_pct = 0.0
        if check_uvs:
            uv_cat = np.concatenate(check_uvs, axis=0)
            ov = _count_uv_overlaps(uv_cat, res=256)
            cov_n = int((ov > 0).sum())
            over_n = int((ov > 1).sum())
            overlap_pct = (100.0 * over_n / max(cov_n, 1)) if cov_n else 0.0

        if out_of_bounds_uvs > 0:
            uv_blockers.append(f"Set {si}: {out_of_bounds_uvs} part(s) have UVs outside [0, 1]")
        if zero_uv_tris > 0:
            warnings.append(f"Set {si}: {zero_uv_tris} zero-area UV triangles")
        if overlap_pct > max_overlap_pct:
            uv_blockers.append(f"Set {si}: UV overlap {overlap_pct:.2f}% exceeds limit {max_overlap_pct:.1f}%")

        achieved_tpm = math.sqrt(max(total_uv_area, 1e-9) / max(total_3d_area, 1e-9)) * atlas_size
        texture_sets.append({
            "index": si,
            "atlasSize": atlas_size,
            "canonicalObjects": c_objs,
            "sharedCopyObjects": s_copies,
            "allObjects": [*c_objs, *s_copies],
            "partNames": [o.name for o in [*c_objs, *s_copies]],
            "uvOverlapPct": round(overlap_pct, 3),
            "zeroAreaUvTris": zero_uv_tris,
            "texelsPerMetre": round(achieved_tpm, 1),
            "surfaceAreaM2": round(total_3d_area, 4),
        })

    blockers += uv_blockers
    report = {
        "passed": len(blockers) == 0,
        "blockers": blockers,
        "uvBlockers": uv_blockers,
        "warnings": warnings,
        "parts": part_names,
        "bounds": {"min": [round(float(x), 4) for x in bmin], "max": [round(float(x), 4) for x in bmax]},
        "longestM": round(longest, 4),
        "textureSetCount": len(texture_sets),
        "textureSets": texture_sets,
        "targetTexelDensity": texel_density,
    }
    if strict and not report["passed"]:
        raise ReadyCheckError("; ".join(blockers), report)
    return report


def _count_uv_overlaps(uv_tris: np.ndarray, res: int = 256) -> np.ndarray:
    """Fast rasterized overlap counter on canonical UV triangles."""
    counts = np.zeros((res, res), dtype=np.int32)
    px = uv_tris * np.float32(res)
    for t in range(len(px)):
        a, b, c = px[t]
        x0 = int(max(0, math.floor(min(a[0], b[0], c[0]))))
        x1 = int(min(res - 1, math.ceil(max(a[0], b[0], c[0]))))
        y0 = int(max(0, math.floor(min(a[1], b[1], c[1]))))
        y1 = int(min(res - 1, math.ceil(max(a[1], b[1], c[1]))))
        if x1 < x0 or y1 < y0:
            continue
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-8:
            continue
        gx, gy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )
        inv_d = np.float32(1.0 / d)
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) * inv_d
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) * inv_d
        w2 = np.float32(1.0) - w0 - w1
        # Shrink slightly inward by 0.5 px to avoid false overlaps along shared edges
        eps = np.float32(0.5 / max(1.0, math.sqrt(abs(d))))
        inside = (w0 > eps) & (w1 > eps) & (w2 > eps)
        if inside.any():
            yy, xx = np.nonzero(inside)
            counts[y0 + yy, x0 + xx] += 1
    return counts


@contextmanager
def _atlas_bake_target(objects, *, enabled):
    """Bake a single static UV atlas in one Cycles target per pass.

    Cycles rebuilds its bake target for each selected object. Join temporary
    copies only. Keep original nodes for attribute rasterization and export.
    """
    if not enabled or len(objects) < 2:
        yield objects
        return
    uv_names = set()
    for obj in objects:
        mesh = obj.data
        if (len(mesh.uv_layers) != 1 or mesh.shape_keys or obj.modifiers or obj.hide_render
                or any(slot.link != "DATA" for slot in obj.material_slots)
                or obj.matrix_world.to_3x3().determinant() <= 0):
            yield objects
            return
        uv_names.add(mesh.uv_layers.active.name)
    if len(uv_names) != 1:
        yield objects
        return
    active = bpy.context.view_layer.objects.active
    selected = list(bpy.context.selected_objects)
    temps, meshes = [], []
    try:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in objects:
            copy = obj.data.copy()
            meshes.append(copy.name)
            proxy = bpy.data.objects.new("_AtlasBake", copy)
            temps.append(proxy.name)
            bpy.context.scene.collection.objects.link(proxy)
            proxy.matrix_world = obj.matrix_world
            proxy.select_set(True)
            obj.hide_render = True
        target = bpy.data.objects[temps[0]]
        bpy.context.view_layer.objects.active = target
        if "FINISHED" not in bpy.ops.object.join():
            raise RuntimeError("Could not join the temporary atlas bake targets")
        bpy.context.view_layer.update()
        if len(target.data.polygons) != sum(len(o.data.polygons) for o in objects):
            raise RuntimeError("Temporary atlas does not cover all source polygons")
        yield [target]
    finally:
        for name in temps:
            if name in bpy.data.objects:
                bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        for name in meshes:
            mesh = bpy.data.meshes.get(name)
            if mesh is not None and not mesh.users:
                bpy.data.meshes.remove(mesh)
        for obj in objects:
            obj.hide_render = False
        bpy.ops.object.select_all(action="DESELECT")
        for obj in selected:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = active
        bpy.context.view_layer.update()


def _bake_cycles_passes(
    objects,
    materials,
    longest: float,
    ao_res: int,
    thk_res: int,
    norm_res: int,
    *,
    shared_copy_objects=None,
    high_poly_objects=None,
    ao_samples: int = 8,
    thickness_samples: int = 6,
    bevel_samples: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Cycles CPU bakes for AO, inverted-normal Thickness, and Tangent Normal (Bevel or High-to-Low)."""
    scene = bpy.context.scene
    prev_engine = scene.render.engine
    prev_device = scene.cycles.device
    prev_samples = scene.cycles.samples
    prev_denoise = scene.cycles.use_denoising
    prev_bounces = scene.cycles.max_bounces
    prev_clear = scene.render.bake.use_clear
    prev_margin = scene.render.bake.margin
    prev_margin_type = getattr(scene.render.bake, "margin_type", None)
    prev_normal_space = scene.render.bake.normal_space
    prev_s2a = scene.render.bake.use_selected_to_active
    prev_cage = scene.render.bake.cage_extrusion
    prev_ray = scene.render.bake.max_ray_distance
    prev_world = scene.world

    ao_img = bpy.data.images.new("_StudioBake_AO", width=ao_res, height=ao_res, alpha=False, float_buffer=True)
    ao_img.colorspace_settings.name = "Non-Color"
    thk_img = bpy.data.images.new("_StudioBake_Thickness", width=thk_res, height=thk_res, alpha=False, float_buffer=True)
    thk_img.colorspace_settings.name = "Non-Color"
    norm_img = bpy.data.images.new("_StudioBake_Normal", width=norm_res, height=norm_res, alpha=False, float_buffer=True)
    norm_img.colorspace_settings.name = "Non-Color"

    saved_states = []
    temp_nodes = []
    ao_world = bpy.data.worlds.new("_StudioBake_World")
    ao_world.use_nodes = True
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 0
        scene.render.bake.use_clear = True
        scene.render.bake.use_selected_to_active = False
        if prev_margin_type is not None:
            scene.render.bake.margin_type = "EXTEND"
        scene.render.bake.normal_space = "TANGENT"
        scene.world = ao_world

        ao_dist = float(np.clip(0.18 * longest, 0.06, 0.65))
        thk_dist = float(np.clip(0.35 * longest, 0.08, 1.20))
        bevel_radius = float(np.clip(0.004 * longest, 0.0012, 0.012))

        shared_set = {ob.name for ob in (shared_copy_objects or [])}
        canonical_objects = [ob for ob in objects if ob.name not in shared_set] or list(objects)

        def _select(target_objs):
            bpy.ops.object.select_all(action="DESELECT")
            for ob in target_objs:
                ob.select_set(True)
            bpy.context.view_layer.objects.active = target_objs[0]

        for mat in materials:
            if not mat.use_nodes:
                mat.use_nodes = True
            nt = mat.node_tree
            out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out_node is None:
                out_node = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            orig_surf = [(lk.from_socket, lk.to_socket) for lk in out_node.inputs["Surface"].links]
            orig_norm = [(lk.from_socket, lk.to_socket) for lk in bsdf.inputs["Normal"].links]
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.name = "_StudioBake_Target"
            saved_states.append((mat, nt, out_node, bsdf, orig_surf, orig_norm, tex_node))
            temp_nodes.append((nt, tex_node))

        # --- Pass 1: Ambient Occlusion ---
        ao_nodes_tmp = []
        for mat, nt, out_node, bsdf, orig_surf, orig_norm, tex_node in saved_states:
            tex_node.image = ao_img
            nt.nodes.active = tex_node
            ao_n = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao_n.samples = 4
            ao_n.inside = False
            ao_n.inputs["Distance"].default_value = ao_dist
            emit_n = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(ao_n.outputs["AO"], emit_n.inputs["Color"])
            for lk in list(out_node.inputs["Surface"].links):
                nt.links.remove(lk)
            nt.links.new(emit_n.outputs["Emission"], out_node.inputs["Surface"])
            ao_nodes_tmp.append((nt, ao_n, emit_n))

        _select(canonical_objects)
        scene.cycles.samples = int(max(4, ao_samples))
        scene.render.bake.margin = bake_padding_px(ao_res)
        bpy.ops.object.bake(type="EMIT")

        ao_px = np.empty(ao_res * ao_res * 4, np.float32)
        ao_img.pixels.foreach_get(ao_px)
        ao_arr = np.clip(ao_px.reshape(ao_res, ao_res, 4)[:, :, 0].copy(), 0.0, 1.0)

        # Max-blend AO across shared/mirrored copies so no copy carries another's contact shadow
        for copy_ob in (shared_copy_objects or []):
            ao_copy_img = bpy.data.images.new("_StudioBake_AO_Copy", width=ao_res, height=ao_res, alpha=False, float_buffer=True)
            ao_copy_img.colorspace_settings.name = "Non-Color"
            try:
                for _, nt, _, _, _, _, tex_node in saved_states:
                    tex_node.image = ao_copy_img
                    nt.nodes.active = tex_node
                _select([copy_ob])
                scene.render.bake.margin = 2
                bpy.ops.object.bake(type="EMIT")
                cpx = np.empty(ao_res * ao_res * 4, np.float32)
                ao_copy_img.pixels.foreach_get(cpx)
                c_rgba = cpx.reshape(ao_res, ao_res, 4)
                hit = c_rgba[:, :, 3] > 0.5
                if hit.any():
                    ao_arr[hit] = np.maximum(ao_arr[hit], np.clip(c_rgba[:, :, 0][hit], 0.0, 1.0))
            finally:
                bpy.data.images.remove(ao_copy_img)

        # --- Pass 2: Multi-scale Volumetric Thickness (inverted-normal AO at 3 distance scales) ---
        # Cycles AO returns 0 if an inward ray hits within Distance and 1 if it escapes; averaging
        # 3 geometric scales produces a smooth, high-contrast [0, 1] thickness map (thin tip -> 0, thick core -> 1).
        thk_scales = (
            float(np.clip(0.035 * longest, 0.012, 0.25)),
            float(np.clip(0.11 * longest, 0.04, 0.60)),
            float(np.clip(0.28 * longest, 0.10, 1.40)),
        )
        for _, nt, _, _, _, _, tex_node in saved_states:
            tex_node.image = thk_img
            nt.nodes.active = tex_node
        _select(canonical_objects)
        scene.cycles.samples = int(max(4, thickness_samples))
        scene.render.bake.margin = bake_padding_px(thk_res)
        thk_acc = np.zeros((thk_res, thk_res), dtype=np.float32)
        thk_px = np.empty(thk_res * thk_res * 4, np.float32)
        for sc_dist in thk_scales:
            for nt, ao_n, _ in ao_nodes_tmp:
                ao_n.inside = True
                ao_n.inputs["Distance"].default_value = sc_dist
            bpy.ops.object.bake(type="EMIT")
            thk_img.pixels.foreach_get(thk_px)
            thk_acc += np.clip(thk_px.reshape(thk_res, thk_res, 4)[:, :, 0], 0.0, 1.0)
        thk_arr = np.clip(thk_acc / float(len(thk_scales)), 0.0, 1.0)

        for nt, ao_n, emit_n in ao_nodes_tmp:
            nt.nodes.remove(ao_n)
            nt.nodes.remove(emit_n)

        # --- Pass 3: Tangent Normal (High-to-Low cage bake OR Bevel-shader bake) ---
        bevel_nodes_tmp = []
        use_high_poly = bool(high_poly_objects)
        for mat, nt, out_node, bsdf, orig_surf, orig_norm, tex_node in saved_states:
            tex_node.image = norm_img
            nt.nodes.active = tex_node
            for lk in list(out_node.inputs["Surface"].links):
                nt.links.remove(lk)
            nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
            for lk in list(bsdf.inputs["Normal"].links):
                nt.links.remove(lk)
            if not use_high_poly:
                bev = nt.nodes.new("ShaderNodeBevel")
                bev.samples = int(max(2, bevel_samples))
                bev.inputs["Radius"].default_value = bevel_radius
                nt.links.new(bev.outputs["Normal"], bsdf.inputs["Normal"])
                bevel_nodes_tmp.append((nt, bev))

        scene.cycles.samples = 1
        scene.render.bake.margin = max(4, bake_padding_px(norm_res))
        if use_high_poly:
            scene.render.bake.use_selected_to_active = True
            scene.render.bake.cage_extrusion = float(np.clip(0.02 * longest, 0.005, 0.08))
            scene.render.bake.max_ray_distance = float(np.clip(0.05 * longest, 0.015, 0.25))
            bpy.ops.object.select_all(action="DESELECT")
            for hp in high_poly_objects:
                hp.select_set(True)
            for ob in canonical_objects:
                ob.select_set(True)
            bpy.context.view_layer.objects.active = canonical_objects[0]
            bpy.ops.object.bake(type="NORMAL")
        else:
            _select(canonical_objects)
            bpy.ops.object.bake(type="NORMAL")

        norm_px = np.empty(norm_res * norm_res * 4, np.float32)
        norm_img.pixels.foreach_get(norm_px)
        norm_arr = np.clip(norm_px.reshape(norm_res, norm_res, 4)[:, :, :3].copy(), 0.0, 1.0)

        for nt, bev in bevel_nodes_tmp:
            nt.nodes.remove(bev)
        return ao_arr, thk_arr, norm_arr
    finally:
        for mat, nt, out_node, bsdf, orig_surf, orig_norm, tex_node in saved_states:
            for lk in list(out_node.inputs["Surface"].links):
                nt.links.remove(lk)
            for f_s, t_s in orig_surf:
                nt.links.new(f_s, t_s)
            for lk in list(bsdf.inputs["Normal"].links):
                nt.links.remove(lk)
            for f_s, t_s in orig_norm:
                nt.links.new(f_s, t_s)
        for nt, node in temp_nodes:
            if node.name in nt.nodes:
                nt.nodes.remove(node)
        for im in (ao_img, thk_img, norm_img):
            if im.name in bpy.data.images:
                bpy.data.images.remove(im)
        scene.world = prev_world
        if ao_world.name in bpy.data.worlds:
            bpy.data.worlds.remove(ao_world)
        scene.render.engine = prev_engine
        scene.cycles.device = prev_device
        scene.cycles.samples = prev_samples
        scene.cycles.use_denoising = prev_denoise
        scene.cycles.max_bounces = prev_bounces
        scene.render.bake.use_clear = prev_clear
        scene.render.bake.margin = prev_margin
        if prev_margin_type is not None:
            scene.render.bake.margin_type = prev_margin_type
        scene.render.bake.normal_space = prev_normal_space
        scene.render.bake.use_selected_to_active = prev_s2a
        scene.render.bake.cage_extrusion = prev_cage
        scene.render.bake.max_ray_distance = prev_ray


def compute_part_bake_stats(bakes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compute per-part geometric & bake statistics (measurements, never material answers)."""
    covered = np.asarray(bakes["covered"], dtype=bool)
    part_id = bakes["part_id"]
    part_names: list[str] = list(bakes.get("part_names") or [])
    part_axes: dict[int, dict[str, Any]] = bakes.get("part_axes") or {}
    ao = bakes["ao"]
    curv = bakes["curvature"]
    thk = bakes["thickness"]
    stats: dict[str, dict[str, Any]] = {}
    for pid, pname in enumerate(part_names):
        m = covered & (part_id == pid)
        if not m.any():
            continue
        ao_v = ao[m]
        cv_v = curv[m]
        tk_v = thk[m]
        ax = part_axes.get(pid) or {}
        wmin = np.asarray(ax.get("world_min", [0.0, 0.0, 0.0]), dtype=np.float32)
        wmax = np.asarray(ax.get("world_max", [0.0, 0.0, 0.0]), dtype=np.float32)
        dims = np.maximum(wmax - wmin, 0.0)
        stats[pname] = {
            "part": pname,
            "texels": int(m.sum()),
            "sizeM": [round(float(x), 4) for x in dims],
            "longestM": round(float(dims.max()), 4),
            "localSpanM": [round(float(x), 4) for x in (ax.get("local_span") or dims.tolist())],
            "principalAxes": [[round(float(v), 4) for v in row] for row in (ax.get("axes") or [[1, 0, 0], [0, 1, 0], [0, 0, 1]])],
            "ao": {
                "mean": round(float(ao_v.mean()), 4),
                "p10": round(float(np.percentile(ao_v, 10.0)), 4),
                "p90": round(float(np.percentile(ao_v, 90.0)), 4),
            },
            "curvature": {
                "convexPct": round(float((cv_v > 0.25).mean() * 100.0), 2),
                "concavePct": round(float((cv_v < -0.25).mean() * 100.0), 2),
                "meanAbs": round(float(np.abs(cv_v).mean()), 4),
            },
            "thickness": {
                "mean": round(float(tk_v.mean()), 4),
                "p10": round(float(np.percentile(tk_v, 10.0)), 4),
                "p90": round(float(np.percentile(tk_v, 90.0)), 4),
            },
        }
    return stats


def compute_touching_parts(objects, *, tolerance: float | None = None) -> dict[str, list[str]]:
    """Measure which named mesh parts physically touch (or sit within `tolerance` metres) of each other."""
    mesh_objs = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.vertices) > 0]
    if not mesh_objs:
        return {}
    clouds: dict[str, np.ndarray] = {}
    aabbs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_min = np.array([1e9, 1e9, 1e9], dtype=np.float32)
    all_max = np.array([-1e9, -1e9, -1e9], dtype=np.float32)
    for ob in mesh_objs:
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        w = np.asarray(ob.matrix_world, np.float32)
        wco = co.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        if len(tris) >= 3:
            p3 = wco[tris].reshape(-1, 3, 3)
            centers = p3.mean(axis=1)
            pts = np.vstack([wco, centers])
        else:
            pts = wco
        if len(pts) > 512:
            step = max(1, len(pts) // 512)
            pts = pts[::step]
        clouds[ob.name] = pts
        bmin, bmax = pts.min(axis=0), pts.max(axis=0)
        aabbs[ob.name] = (bmin, bmax)
        all_min = np.minimum(all_min, bmin)
        all_max = np.maximum(all_max, bmax)

    longest = float(np.max(all_max - all_min))
    tol = float(tolerance) if tolerance is not None else float(np.clip(0.025 * longest, 0.008, 0.08))
    tol2 = tol * tol
    names = [o.name for o in mesh_objs]
    adj: dict[str, set[str]] = {n: set() for n in names}
    for i in range(len(names)):
        ni = names[i]
        bi0, bi1 = aabbs[ni]
        pi = clouds[ni]
        for j in range(i + 1, len(names)):
            nj = names[j]
            bj0, bj1 = aabbs[nj]
            if np.any(bi0 > bj1 + tol) or np.any(bj0 > bi1 + tol):
                continue
            pj = clouds[nj]
            # Exact squared distance between sampled clouds (chunked to stay tiny in memory)
            touching = False
            for s in range(0, len(pi), 64):
                diff = pi[s : s + 64, None, :] - pj[None, :, :]
                d2 = np.sum(diff * diff, axis=-1)
                if float(d2.min()) <= tol2:
                    touching = True
                    break
            if touching:
                adj[ni].add(nj)
                adj[nj].add(ni)
    return {k: sorted(v) for k, v in adj.items()}


def bake_geometry_maps(
    objects,
    *,
    size: int,
    longest: float | None = None,
    shared_copy_objects=None,
    high_poly_objects=None,
    part_material_tags: dict[str, set[str]] | None = None,
    near_part_targets: set[str] | None = None,
    all_scene_objects=None,
    ao_samples: int = 8,
    thickness_samples: int = 4,
    bevel_samples: int = 4,
    crease_deg: float = 28.0,
    proximity_falloff: float | None = None,
) -> dict[str, Any]:
    """Stage 2: Measure the shape — bake AO, signed curvature, thickness, world normal/position,
    tangent frame, part_id, tangent_normal, and material-proximity fields into UV space.
    """
    sz = int(size)
    pad_px = bake_padding_px(sz)
    mesh_objs = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not mesh_objs:
        raise RuntimeError("bake_geometry_maps requires at least one non-empty mesh object")

    # Never rasterize shared/mirrored copy objects on top of their canonical source UV islands!
    if shared_copy_objects is None:
        _, _, discovered_shared = _discover_copy_groups(mesh_objs)
        shared_set = set(discovered_shared)
        shared_copy_objects = [o for o in mesh_objs if o.name in shared_set]
    else:
        shared_set = {o.name for o in shared_copy_objects}
    rast_objs = [o for o in mesh_objs if o.name not in shared_set] or list(mesh_objs)

    per_curv, per_hard, per_edge_curv = _mesh_vertex_curvature(rast_objs, crease_deg=crease_deg)
    uvs, positions, normals, curvs, hards, edge_curvs, parts, slots = [], [], [], [], [], [], [], []
    materials: list[Any] = []
    part_names: list[str] = []

    for pid, ob in enumerate(rast_objs):
        part_names.append(ob.name)
        me = ob.data
        me.calc_loop_triangles()
        cnt = len(me.loop_triangles)
        if cnt == 0:
            continue
        loops = np.empty(cnt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", loops)
        verts = np.empty(cnt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", verts)
        poly = np.empty(cnt, np.int32)
        me.loop_triangles.foreach_get("polygon_index", poly)
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        world = np.asarray(ob.matrix_world, np.float32)
        wco = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        corner = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", corner)
        # Normal matrix = inverse transpose of upper 3x3
        rot3 = world[:3, :3]
        try:
            nmat = np.linalg.inv(rot3).T.astype(np.float32)
        except np.linalg.LinAlgError:
            # Degenerate/singular world scale: fall back to the raw 3x3 basis.
            nmat = rot3
        wnor = corner.reshape(-1, 3) @ nmat.T
        wnor /= np.maximum(np.linalg.norm(wnor, axis=-1, keepdims=True), 1e-8)

        mat_idx = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", mat_idx)
        local_slots = []
        if len(me.materials) == 0:
            default_mat = bpy.data.materials.new(f"_Mat_{ob.name}")
            default_mat.use_nodes = True
            me.materials.append(default_mat)
        for mat in me.materials:
            if mat is None:
                mat = bpy.data.materials.new(f"_Mat_{ob.name}")
                mat.use_nodes = True
            if mat not in materials:
                materials.append(mat)
            local_slots.append(materials.index(mat))

        uvs.append(uv.reshape(-1, 2)[loops].reshape(-1, 3, 2))
        positions.append(wco[verts].reshape(-1, 3, 3))
        normals.append(wnor[loops].reshape(-1, 3, 3))
        curvs.append(per_curv[pid])
        hards.append(per_hard[pid])
        edge_curvs.append(per_edge_curv[pid])
        parts.append(np.full(cnt, pid, np.int32))
        slots.append(np.asarray(local_slots, np.int32)[np.clip(mat_idx[poly], 0, len(local_slots) - 1)])

    all_uv = np.concatenate(uvs, axis=0)
    all_pos = np.concatenate(positions, axis=0)
    all_nor = np.concatenate(normals, axis=0)
    all_curv = np.concatenate(curvs, axis=0)
    all_hard = np.concatenate(hards, axis=0)
    all_edge_curv = np.concatenate(edge_curvs, axis=0)
    all_part = np.concatenate(parts, axis=0)
    all_slot = np.concatenate(slots, axis=0)

    all_tan, all_bitan = compute_triangle_tangent_frames(all_pos, all_nor, all_uv)

    # Global scene bounds for consistent scale & proximity across multi-set assets
    bound_objs = all_scene_objects if all_scene_objects else mesh_objs
    bpts = []
    for ob in bound_objs:
        if ob.type != "MESH" or not len(ob.data.vertices):
            continue
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        w = np.asarray(ob.matrix_world, np.float32)
        bpts.append(co.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3])
    bstack = np.vstack(bpts) if bpts else all_pos.reshape(-1, 3)
    bbox_min = bstack.min(axis=0).astype(np.float32)
    bbox_max = bstack.max(axis=0).astype(np.float32)
    eff_longest = float(longest) if longest is not None else max(float((bbox_max - bbox_min).max()), 1e-4)

    # Rasterize geometry attributes at full atlas size
    edge_band_m = float(np.clip(0.028 * eff_longest, 0.008, 0.08))
    rast = rasterize_geometry(
        all_uv, all_pos, all_nor, all_tan, all_bitan, all_curv, all_hard, all_part, all_slot, sz,
        all_edge_curv=all_edge_curv, edge_band_m=edge_band_m,
    )
    covered = rast["covered"]

    # Run Cycles CPU bakes (AO, Thickness, Tangent Normal)
    ao_res = min(sz, 512)
    thk_res = min(sz, 256)
    norm_res = min(sz, 2048)
    with _atlas_bake_target(mesh_objs, enabled=not high_poly_objects and not shared_copy_objects) as targets:
        ao_raw, thk_raw, norm_raw = _bake_cycles_passes(
            targets,
            materials,
            eff_longest,
            ao_res,
            thk_res,
            norm_res,
            shared_copy_objects=shared_copy_objects,
            high_poly_objects=high_poly_objects,
            ao_samples=ao_samples,
            thickness_samples=thickness_samples,
            bevel_samples=bevel_samples,
        )

    # Smooth & upsample AO and Thickness
    cov_ao = resize_bilinear(covered.astype(np.float32), ao_res, ao_res) > 0.5
    ao_smooth = smooth_masked_3x3(ao_raw, cov_ao, rounds=2)
    ao_full = np.clip(resize_bilinear(ao_smooth, sz, sz), 0.0, 1.0)

    cov_thk = resize_bilinear(covered.astype(np.float32), thk_res, thk_res) > 0.5
    thk_smooth = smooth_masked_3x3(thk_raw, cov_thk, rounds=2)
    thk_full = np.clip(resize_bilinear(thk_smooth, sz, sz), 0.0, 1.0)

    # Clean Bevel Normal (mask to hard/creased edges when not using high-poly bake)
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    if high_poly_objects:
        norm_clean = resize_bilinear(norm_raw, sz, sz)
    else:
        hard_dil = dilate_field(rast["hard_edge"], covered, max(2, sz // 256))
        hard_soft = smooth_masked_3x3(hard_dil, covered, rounds=2)
        norm_up = resize_bilinear(norm_raw, sz, sz)
        w_bev = hard_soft[:, :, None]
        norm_clean = flat_n * (1.0 - w_bev) + norm_up * w_bev
    # Renormalize tangent normal
    nv = norm_clean * 2.0 - 1.0
    nv[:, :, 2] = np.maximum(nv[:, :, 2], 0.05)
    nv /= np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-8)
    norm_clean = np.clip(nv * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    norm_clean[~covered] = flat_n

    # Boost curvature slightly using bevel tangent-normal deviation so sharp bevel edges pick up crisp wear
    bevel_mag = np.clip(np.hypot(nv[:, :, 0], nv[:, :, 1]) * 1.4, 0.0, 1.0)
    curv_combined = rast["curvature"].copy()
    curv_combined = np.where(
        curv_combined >= 0.0,
        np.maximum(curv_combined, bevel_mag * 0.65),
        np.minimum(curv_combined, -bevel_mag * 0.55),
    )
    curv_combined = np.clip(smooth_masked_3x3(curv_combined, covered, rounds=1), -1.0, 1.0)

    # Material-group and named-part proximity fields
    pad = uv_padding(covered, pad_px)
    def _sample_object_surface_cloud(ob, slot) -> np.ndarray:
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        w = np.asarray(ob.matrix_world, np.float32)
        wco = co.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
        me.calc_loop_triangles()
        tris = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        faces = tris.reshape(-1, 3)
        if slot is not None:
            poly = np.empty(len(faces), np.int32)
            me.loop_triangles.foreach_get("polygon_index", poly)
            assigned = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", assigned)
            faces = faces[assigned[poly] == slot]
        if not len(faces):
            raise ValueError(f"Surface {ob.name!r} slot {slot} has no triangles for proximity sampling.")
        p3 = wco[faces]
        bary = []
        steps = 5
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                u_b = i / float(steps)
                v_b = j / float(steps)
                bary.append((u_b, v_b, 1.0 - u_b - v_b))
        bary_arr = np.asarray(bary, dtype=np.float32)
        sampled = np.einsum("tcj,kc->tkj", p3, bary_arr).reshape(-1, 3)
        return sampled  # The barycentric samples include the three vertices of each selected face.

    proximity_maps: dict[tuple[str, str], np.ndarray] = {}
    falloff = float(proximity_falloff) if proximity_falloff is not None else proximity_span(eff_longest)
    if part_material_tags or near_part_targets:
        targets = proximity_sources(bound_objs, part_material_tags, near_part_targets)
        fields = {}
        for key, selection in targets.items():
            identity = frozenset((ob.as_pointer(), slot) for ob, slot in selection)
            if identity not in fields:
                cloud = np.concatenate([_sample_object_surface_cloud(ob, slot) for ob, slot in selection])
                prox = compute_material_proximity(
                    rast["position_ws"], covered, cloud, bbox_min, bbox_max, falloff=falloff, grid_res=48
                )
                fields[identity] = pad(prox)
                del cloud, prox
            proximity_maps[key] = fields[identity]

    # Dilate all fields across UV island borders
    pos_dil = pad(rast["position_ws"])
    nor_dil = pad(rast["normal_ws"])
    nor_dil /= np.maximum(np.linalg.norm(nor_dil, axis=-1, keepdims=True), 1e-8)
    tan_dil = pad(rast["tangent_ws"])
    tan_dil /= np.maximum(np.linalg.norm(tan_dil, axis=-1, keepdims=True), 1e-8)
    bit_dil = pad(rast["bitangent_ws"])
    bit_dil /= np.maximum(np.linalg.norm(bit_dil, axis=-1, keepdims=True), 1e-8)
    ao_dil = np.clip(pad(ao_full), 0.0, 1.0)
    thk_dil = np.clip(pad(thk_full), 0.0, 1.0)
    curv_dil = np.clip(pad(curv_combined), -1.0, 1.0)
    tnorm_dil = np.clip(pad(norm_clean), 0.0, 1.0)
    part_dil = pad(rast["part_id"])
    slot_dil = pad(rast["slot_id"])

    part_axes = compute_part_principal_axes(all_pos, all_part, part_names)

    bakes = {
        "size": sz,
        "pad_px": pad_px,
        "covered": covered,
        "position_ws": pos_dil,
        "normal_ws": nor_dil,
        "tangent_ws": tan_dil,
        "bitangent_ws": bit_dil,
        "ao": ao_dil,
        "curvature": curv_dil,
        "thickness": thk_dil,
        "tangent_normal": tnorm_dil,
        "part_id": part_dil,
        "slot_id": slot_dil,
        "part_names": part_names,
        "materials": materials,
        "part_axes": part_axes,
        "material_proximity": proximity_maps,
        "proximity_falloff": falloff,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "longest": eff_longest,
    }
    check = validate_bakes(bakes)
    # The established coverage includes extended border samples used for filtering.
    # Keep the exact pixel-centre count alongside it for diagnosing fragmented UVs.
    check["interiorTexels"] = int(np.count_nonzero(rast["overlap_count"]))
    check["interiorRatio"] = round(check["interiorTexels"] / covered.size, 4)
    bakes["validation"] = check
    if not check["passed"]:
        raise RuntimeError(f"Stage 2 bake validation failed: {'; '.join(check['errors'])}")
    return bakes
