"""Tests for the 3D ground-truth metrics of core_daemon.fidelity_benchmark (no Blender needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core_daemon.fidelity_benchmark import _spearman, dense_mesh_metrics, vertex_error


def _box(sx: float = 1.0, sy: float = 2.0, sz: float = 0.5, n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Subdivided box surface (shared vertices per face grid)."""
    verts, faces = [], []
    g = np.linspace(-0.5, 0.5, n)
    U, V = np.meshgrid(g, g, indexing="ij")
    for axis in range(3):
        for sign in (-1.0, 1.0):
            p = np.zeros((n * n, 3))
            o = [a for a in range(3) if a != axis]
            p[:, axis] = 0.5 * sign
            p[:, o[0]], p[:, o[1]] = U.ravel(), V.ravel()
            base = sum(len(x) for x in verts)
            verts.append(p)
            for i in range(n - 1):
                for j in range(n - 1):
                    a, b, c, d = base + i * n + j, base + i * n + j + 1, base + (i + 1) * n + j, base + (i + 1) * n + j + 1
                    faces += [[a, b, d], [a, d, c]]
    return np.concatenate(verts) * np.array([sx, sy, sz]), np.array(faces)


def _save(path: Path, v: np.ndarray, f: np.ndarray) -> Path:
    np.savez_compressed(path, verts=v.astype(np.float32), faces=f.astype(np.int32))
    return path


def test_dense_metrics_are_scale_free_and_noise_free(tmp_path: Path):
    v, f = _box()
    gt = _save(tmp_path / "gt.npz", v, f)
    same = dense_mesh_metrics(gt, _save(tmp_path / "s.npz", v * 1.37 + 0.2, f), n=8000)  # uniform scale + shift: no error
    assert same["sameTopology"] is True and same["chamferPct"] < 1e-3
    longer = dense_mesh_metrics(gt, _save(tmp_path / "l.npz", v * np.array([1.0, 1.05, 1.0]), f), n=8000)
    much_longer = dense_mesh_metrics(gt, _save(tmp_path / "ll.npz", v * np.array([1.0, 1.15, 1.0]), f), n=8000)
    assert 0.0 < longer["chamferPct"] < much_longer["chamferPct"]


def test_vertex_error_ignores_uniform_scale(tmp_path: Path):
    v, f = _box()
    gt = _save(tmp_path / "gt.npz", v, f)
    assert vertex_error(gt, v * 2.0 - 1.0)["meanPct"] < 1e-6
    assert vertex_error(gt, v * np.array([1.1, 1.0, 1.0]))["meanPct"] > 0.5


def test_spearman_handles_ties():
    assert abs(_spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert _spearman([1, 1, 2, 3], [5, 5, 6, 7]) > 0.99
    assert _spearman([1, 2, 3], [1, 2, 3]) is None  # too few rows
