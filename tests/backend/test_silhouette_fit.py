"""Tests for core_daemon.silhouette_fit: orthographic silhouette fitting (lattice FFD and per-vertex modes)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from core_daemon.silhouette_fit import fit_npz, fit_silhouettes, match_proportions


def _uv_sphere(nu: int = 40, nv: int = 80) -> tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0, np.pi, nu)
    ph = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    v = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    f = []
    for i in range(nu - 1):
        for j in range(nv):
            a, b = i * nv + j, i * nv + (j + 1) % nv
            c, d = (i + 1) * nv + j, (i + 1) * nv + (j + 1) % nv
            f += [[a, c, b], [b, c, d]]
    return v, np.array(f)


def _superellipsoid_masks(a: float = 0.5, b: float = 1.0, c: float = 0.35, p: float = 4.0, n: int = 200) -> dict[str, np.ndarray]:
    xs, ys, zs = (np.linspace(-r, r, max(8, int(n * r))) for r in (a, b, c))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    V = (np.abs(X / a) ** p + np.abs(Y / b) ** p + np.abs(Z / c) ** p) <= 1.0  # [x, y, z]
    # product image frames: top rows=+X cols=+Y; side rows=-Z cols=+Y; front rows=-Z cols=+X
    return {"top": V.any(2), "side": V.any(0).T[::-1], "front": V.any(1).T[::-1]}


def _split_sphere() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """UV sphere cut at the equator into two separate shells; the equator ring is duplicated (seam pairs)."""
    v, f = _uv_sphere()
    nv = 80
    eq = 20 * nv
    north = (f < eq + nv).all(1)
    south_f = np.where((f[~north] >= eq) & (f[~north] < eq + nv), f[~north] - eq + len(v), f[~north])
    v2 = np.concatenate([v, v[eq : eq + nv]])
    return v2, np.concatenate([f[north], south_f]), np.arange(eq, eq + nv), np.arange(len(v), len(v) + nv)


def test_fit_turns_sphere_into_boxy_target():
    v, f = _uv_sphere()
    masks = _superellipsoid_masks()
    new_v, rep = fit_silhouettes(v, f, masks, iters=200, mode="vertex")  # one closed shell: per-vertex mode
    assert rep["meanIoUBefore"] < 70.0
    assert rep["proportions"]["applied"] is True
    assert rep["meanIoUAfter"] >= 95.0, rep
    assert np.isfinite(new_v).all() and new_v.shape == v.shape


def test_fit_leaves_matching_mesh_alone():
    v, f = _uv_sphere()
    masks = _superellipsoid_masks(a=1.0, b=1.0, c=1.0, p=2.0)
    new_v, rep = fit_silhouettes(v, f, masks, iters=80)
    assert rep["meanIoUBefore"] >= 95.0
    assert rep["meanIoUAfter"] >= rep["meanIoUBefore"] - 0.5
    assert rep["meanDisplacementRatio"] < 0.01, rep


def test_fixed_vertices_do_not_move():
    v, f = _uv_sphere()
    fixed = v[:, 2] > 0.3
    new_v, rep = fit_silhouettes(v, f, _superellipsoid_masks(), fixed_mask=fixed, proportions=False, iters=60, mode="vertex")
    assert np.allclose(new_v[fixed], v[fixed])
    assert not np.allclose(new_v[~fixed], v[~fixed])


def test_match_proportions_scales_x_and_z_only():
    v, _ = _uv_sphere()
    out, rep = match_proportions(v, _superellipsoid_masks(a=0.5, b=1.0, c=0.35, p=2.0))
    size = out.max(0) - out.min(0)
    assert rep["applied"] is True
    assert abs(size[1] - (v[:, 1].max() - v[:, 1].min())) < 1e-9
    assert abs(size[0] / size[1] - 0.5) < 0.03 and abs(size[2] / size[1] - 0.35) < 0.03


def test_fit_npz_round_trip(tmp_path: Path):
    v, f = _uv_sphere(24, 48)
    masks = _superellipsoid_masks()
    sheet = Image.new("RGB", (800, 600), (246, 248, 252))
    for key, (ox, oy) in {"top": (400, 0), "front": (0, 300), "side": (400, 300), "iso": (0, 0)}.items():
        m = masks["side" if key == "iso" else key]
        tile = Image.fromarray(np.where(m[:, :, None], np.array([120, 124, 132], np.uint8), np.array([246, 248, 252], np.uint8)))
        tile.thumbnail((360, 260))
        sheet.paste(tile, (ox + (400 - tile.width) // 2, oy + (300 - tile.height) // 2))
    ref = tmp_path / "ref.png"
    sheet.save(ref)
    mesh_npz, out_npz = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez_compressed(mesh_npz, verts=v.astype(np.float32), faces=f.astype(np.int32), rigid_mask=np.zeros(len(v), bool))
    rep = fit_npz(str(mesh_npz), str(out_npz), str(ref), iters=120)
    assert rep["ok"] is True and out_npz.is_file()
    with np.load(out_npz) as z:
        assert z["verts"].shape == v.shape
    assert rep["meanIoUAfter"] > rep["meanIoUBefore"] + 15.0, rep
    missing = tmp_path / "noface.npz"
    np.savez_compressed(missing, verts=v.astype(np.float32))
    assert fit_npz(str(missing), str(tmp_path / "x.npz"), str(ref))["ok"] is False


def test_lattice_keeps_separate_parts_sealed():
    """Default lattice mode moves every part with one smooth field: coincident vertices of two shells stay together."""
    v, f, seam_a, seam_b = _split_sphere()
    masks = _superellipsoid_masks()
    lat_v, rep = fit_silhouettes(v, f, masks, iters=120)
    assert rep["mode"] == "lattice" and rep["deformationKept"] is True
    assert rep["meanIoUAfter"] > np.mean(list(rep["proportions"]["iouAfterScale"].values())) + 0.5
    assert np.abs(lat_v[seam_a] - lat_v[seam_b]).max() < 1e-9
    # per-vertex mode has no coupling across shells and tears the seam open
    vert_v, _ = fit_silhouettes(v, f, masks, iters=120, mode="vertex")
    assert np.abs(vert_v[seam_a] - vert_v[seam_b]).max() > 0.01


def test_lattice_moves_fixed_pieces_rigidly():
    v, f = _uv_sphere()
    fixed = v[:, 2] > 0.6  # one connected cap
    # proportions=False isolates the deformation stage (the global aspect match scales every part alike)
    new_v, rep = fit_silhouettes(v, f, _superellipsoid_masks(), fixed_mask=fixed, iters=80, proportions=False, min_gain_iou=0.0)
    d = new_v[fixed] - v[fixed]
    assert np.linalg.norm(new_v - v, axis=1).max() > 1e-3  # the field did move the mesh
    assert rep["lattice"]["rigidPieces"] == 1
    assert np.abs(d - d.mean(0)).max() < 1e-9  # pure translation


def test_small_gains_keep_the_proportion_match():
    """When proportions already explain the silhouettes, the deformation must not be kept for noise-level gains."""
    v, f = _uv_sphere()
    masks = _superellipsoid_masks(a=0.6, b=1.0, c=0.6, p=2.0)  # an ellipsoid: exactly a scaled sphere
    new_v, rep = fit_silhouettes(v, f, masks, iters=80)
    assert rep["proportions"]["applied"] is True
    assert rep["deformationKept"] is False
    sx = (new_v[:, 0].max() - new_v[:, 0].min()) / (new_v[:, 1].max() - new_v[:, 1].min())
    assert abs(sx - 0.6) < 0.03
