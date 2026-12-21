"""Stage 1 quality tests & sheet: Scale, units, axes, and pivots."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pytest

from core_daemon.delivery_audit import audit_delivery
from core_daemon.game_asset import _check_geometry
from core_daemon.stage_quality import check_scale_and_pivots, load_stage_thresholds
from core_daemon.store import Problem

from stage_quality_helpers import (
    REAL_MODELS,
    require_real_models,
    SHEETS_DIR,
    compose_contact_sheet,
    load_glb_world_parts,
    make_box_mesh,
    render_shaded_tile,
    save_sheet_jpg,
    write_glb_parts,
)

SHEET_PATH = SHEETS_DIR / "scale_pivots.jpg"


def _build_fixtures(tmp_dir: Path) -> list[dict[str, Any]]:
    """Build 4 synthetic GLB fixtures: 1 clean + 3 with planted scale/axis/pivot defects."""
    fixtures: list[dict[str, Any]] = []

    # Pedestal (0.8w x 1.0h x 0.4d) grounded at y=0, centered at x=0, z=0
    ped_p, ped_f, ped_n, ped_u = make_box_mesh((0.8, 1.0, 0.4), (0.0, 0.5, 0.0))
    # Door (0.4w x 0.8h x 0.06d) hinged along right edge x=+0.4, z=+0.2, y in [0.1, 0.9]
    # In local space of hinge pivot at (0.4, 0.5, 0.2), door spans x in [-0.4, 0.0], y in [-0.4, 0.4], z in [0.0, 0.06]
    door_local_p, door_f, door_n, door_u = make_box_mesh((0.4, 0.8, 0.06), (-0.2, 0.0, 0.03))
    door_joint = [{"name": "Door", "type": "hinge", "axis": [0.0, 1.0, 0.0], "origin": [0.4, 0.5, 0.2]}]

    # 1. Clean fixture
    clean_path = write_glb_parts(
        tmp_dir / "clean_hinged_box.glb",
        [
            {"name": "Pedestal", "positions": ped_p, "faces": ped_f, "normals": ped_n, "uvs": ped_u, "translation": [0.0, 0.0, 0.0]},
            {"name": "Door", "positions": door_local_p, "faces": door_f, "normals": door_n, "uvs": door_u, "translation": [0.4, 0.5, 0.2]},
        ],
    )
    fixtures.append({
        "id": "clean_hinged_box",
        "label": "Fixture: Clean (1m + Hinge)",
        "path": clean_path,
        "joints": door_joint,
        "expected_longest": 1.0,
        "expected_tallest_axis": "Y",
        "expect_pass": True,
        "expect_failed_checks": [],
    })

    # 2. Planted defect: cm-as-metres + unapplied node scale [100, 100, 100]
    bad_scale_path = write_glb_parts(
        tmp_dir / "bad_scale_cm.glb",
        [
            {"name": "Pedestal", "positions": ped_p, "faces": ped_f, "normals": ped_n, "uvs": ped_u, "scale": [100.0, 100.0, 100.0]},
        ],
    )
    fixtures.append({
        "id": "bad_scale_cm",
        "label": "Defect: Unapplied 100x Scale",
        "path": bad_scale_path,
        "joints": None,
        "expected_longest": 1.0,
        "expected_tallest_axis": "Y",
        "expect_pass": False,
        "expect_failed_checks": ["unit_scale", "metre_bounds"],
    })

    # 3. Planted defect: Z-up dumped into Y-up (rotated 90 deg around X) + floating off ground (y=+0.35)
    zup_p, zup_f, zup_n, zup_u = make_box_mesh((0.8, 0.4, 1.0), (0.0, 0.55, 0.0))
    bad_axes_path = write_glb_parts(
        tmp_dir / "bad_axes_zup.glb",
        [
            {"name": "Pedestal", "positions": zup_p, "faces": zup_f, "normals": zup_n, "uvs": zup_u},
        ],
    )
    fixtures.append({
        "id": "bad_axes_zup",
        "label": "Defect: Z-up + Floating +0.35m",
        "path": bad_axes_path,
        "joints": None,
        "expected_longest": 1.0,
        "expected_tallest_axis": "Y",
        "expect_pass": False,
        "expect_failed_checks": ["axes_and_grounding"],
    })

    # 4. Planted defect: Door pivot left at world origin far from hinge edge & outside door box
    door_world_p, _, _, _ = make_box_mesh((0.4, 0.8, 0.06), (0.2, 0.5, 0.23))
    bad_pivot_path = write_glb_parts(
        tmp_dir / "bad_pivot_off_axis.glb",
        [
            {"name": "Pedestal", "positions": ped_p, "faces": ped_f, "normals": ped_n, "uvs": ped_u},
            {"name": "Door", "positions": door_world_p, "faces": door_f, "normals": door_n, "uvs": door_u, "translation": [-0.5, 0.0, 0.0]},
        ],
    )
    # Shift door vertices back to world position so Door sits at same spot while pivot is at [-0.5, 0, 0]
    door_shifted_p = door_world_p - np.array([-0.5, 0.0, 0.0], dtype=np.float32)
    bad_pivot_path = write_glb_parts(
        tmp_dir / "bad_pivot_off_axis.glb",
        [
            {"name": "Pedestal", "positions": ped_p, "faces": ped_f, "normals": ped_n, "uvs": ped_u},
            {"name": "Door", "positions": door_shifted_p, "faces": door_f, "normals": door_n, "uvs": door_u, "translation": [-0.5, 0.0, 0.0]},
        ],
    )
    fixtures.append({
        "id": "bad_pivot_off_axis",
        "label": "Defect: Off-Axis Door Pivot",
        "path": bad_pivot_path,
        "joints": door_joint,
        "expected_longest": 1.0,
        "expected_tallest_axis": "Y",
        "expect_pass": False,
        "expect_failed_checks": ["part_pivots"],
    })
    return fixtures


def _render_scale_tile(glb_path: Path, *, width: int = 310, height: int = 260) -> Any:
    """Render a model beside a 1.0 m reference pillar with RGB world axes and per-part pivot crosshairs."""
    parts = load_glb_world_parts(glb_path)
    all_pts = np.vstack([p["points"] for p in parts])
    lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
    span = float(max((hi - lo).max(), 1e-4))

    # Clamp display scale for extreme 100m defect so the 1m reference is still visible next to it (annotated)
    meshes = []
    palette = [
        (146, 172, 206),
        (196, 152, 114),
        (134, 188, 150),
        (182, 140, 192),
        (196, 182, 118),
        (124, 178, 196),
        (188, 134, 134),
    ]
    for i, part in enumerate(parts):
        meshes.append((part["points"], part["faces"], palette[i % len(palette)]))

    # Place 1-metre reference column (0.12m x 1.0m x 0.12m) on the right of the model grounded at y=0
    ref_x = float(hi[0]) + max(0.28, 0.18 * span)
    ref_z = float(0.5 * (lo[2] + hi[2]))
    ref_w = 0.12 if span < 15.0 else max(0.12, span * 0.015)
    ref_p, ref_f, _, _ = make_box_mesh((ref_w, 1.0, ref_w), (ref_x, 0.5, ref_z))
    meshes.append((ref_p.astype(np.float64), ref_f.astype(np.int64), (235, 198, 64)))

    # World RGB axes at origin + 1m tick marks + ground grid lines + per-part pivot mini-axes
    ax_len = min(max(0.35, span * 0.45), max(1.2, span * 0.35))
    lines = [
        (np.array([0.0, 0.0, 0.0]), np.array([ax_len, 0.0, 0.0]), (240, 72, 72), 2),   # +X red
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, ax_len, 0.0]), (72, 224, 96), 2),   # +Y green
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, ax_len]), (72, 148, 248), 2),  # +Z blue
    ]
    # Ground plane y=0 outline around model + 1m reference
    g_lo_x = min(float(lo[0]), 0.0) - 0.1 * span
    g_hi_x = max(float(hi[0]), ref_x + ref_w) + 0.1 * span
    g_lo_z = min(float(lo[2]), 0.0) - 0.1 * span
    g_hi_z = max(float(hi[2]), 0.0) + 0.1 * span
    grid_col = (64, 70, 82)
    lines.extend([
        (np.array([g_lo_x, 0.0, g_lo_z]), np.array([g_hi_x, 0.0, g_lo_z]), grid_col, 1),
        (np.array([g_hi_x, 0.0, g_lo_z]), np.array([g_hi_x, 0.0, g_hi_z]), grid_col, 1),
        (np.array([g_hi_x, 0.0, g_hi_z]), np.array([g_lo_x, 0.0, g_hi_z]), grid_col, 1),
        (np.array([g_lo_x, 0.0, g_hi_z]), np.array([g_lo_x, 0.0, g_lo_z]), grid_col, 1),
    ])

    # 0.25m ticks on the 1m reference pillar
    for ty in (0.25, 0.5, 0.75, 1.0):
        lines.append((
            np.array([ref_x - ref_w * 0.7, ty, ref_z]),
            np.array([ref_x + ref_w * 0.7, ty, ref_z]),
            (255, 255, 255),
            1,
        ))

    markers = [
        (np.array([ref_x, 1.02, ref_z]), (235, 198, 64), 3, "1.0m"),
        (np.array([ax_len, 0.0, 0.0]), (240, 72, 72), 2, "+X"),
        (np.array([0.0, ax_len, 0.0]), (72, 224, 96), 2, "+Y"),
        (np.array([0.0, 0.0, ax_len]), (72, 148, 248), 2, "+Z"),
    ]
    piv_len = max(0.06, span * 0.08)
    for part in parts:
        piv = part["pivot"]
        lines.append((piv, piv + np.array([piv_len, 0, 0]), (255, 120, 120), 1))
        lines.append((piv, piv + np.array([0, piv_len, 0]), (120, 255, 140), 1))
        lines.append((piv, piv + np.array([0, 0, piv_len]), (120, 180, 255), 1))
        markers.append((piv, (255, 120, 220), 3, None))

    view_lo = np.minimum(lo, np.array([min(0.0, g_lo_x), min(0.0, float(lo[1])), min(0.0, g_lo_z)]))
    view_hi = np.maximum(hi, np.array([ref_x + ref_w, max(1.05, float(hi[1])), max(ax_len, g_hi_z)]))
    return render_shaded_tile(
        meshes,
        width,
        height,
        azimuth_deg=34.0,
        elevation_deg=20.0,
        bounds=(view_lo, view_hi),
        lines=lines,
        markers=markers,
    )


def run_stage_scale_pivots(sheet_path: Path | None = SHEET_PATH) -> dict[str, Any]:
    """Run Stage 1 checks on synthetic fixtures + 3 real models and optionally render the contact sheet."""
    tiles = []
    results: dict[str, Any] = {"stage": "scale_pivots", "fixtures": {}, "real": {}}

    with TemporaryDirectory() as tmp:
        fixtures = _build_fixtures(Path(tmp))
        for fx in fixtures:
            rep = check_scale_and_pivots(
                fx["path"],
                joints=fx["joints"],
                expected_longest=fx["expected_longest"],
                expected_tallest_axis=fx["expected_tallest_axis"],
            )
            results["fixtures"][fx["id"]] = rep
            if sheet_path is not None:
                m = rep["metrics"]
                worst_piv = max((p["pivotToBoxDist"] for p in m["parts"]), default=0.0)
                line = f"L={m['longestMeters']:.2f}m sE={m['maxScaleError']:.3f} y0={m['minY']:.2f} piv={worst_piv:.2f}"
                tiles.append((_render_scale_tile(fx["path"]), fx["label"], line, rep["passed"]))

        for name, info in REAL_MODELS.items():
            p = info["path"]
            if not p.is_file():
                continue
            rep = check_scale_and_pivots(p)
            results["real"][name] = rep
            if sheet_path is not None:
                m = rep["metrics"]
                worst_piv = max((pt["pivotToBoxDist"] for pt in m["parts"]), default=0.0)
                line = f"L={m['longestMeters']:.2f}m sE={m['maxScaleError']:.3f} y0={m['minY']:.2f} piv={worst_piv:.2f}"
                tiles.append((_render_scale_tile(p), f"Real: {info['label']}", line, rep["passed"]))

    if sheet_path is not None and tiles:
        cfg = load_stage_thresholds("scalePivots")
        sheet = compose_contact_sheet(
            tiles,
            title="Stage 1: Scale, Units, Axes & Pivots (Yellow Pillar = 1.0 m Reference)",
            subtitle=(
                f"Thresholds: |scale-1|<={cfg['unitScaleTol']}, L in [{cfg['minLongestMeters']}, {cfg['maxLongestMeters']}]m, "
                f"|minY|<={cfg['groundContactTolMeters']}m, pivot<=max({cfg['pivotBoxAbsTolMeters']}m, {cfg['pivotBoxRelTol']:.0%}*L) | "
                "Axes: +X Red, +Y Green, +Z Blue, Magenta=Part Pivot"
            ),
            cols=4,
            max_width=1280,
        )
        save_sheet_jpg(sheet, sheet_path)
        results["sheetPath"] = str(sheet_path)

    return results


def test_stage_scale_pivots_fixtures_and_real_models():
    res = run_stage_scale_pivots(SHEET_PATH)
    assert SHEET_PATH.is_file() and SHEET_PATH.stat().st_size > 10_000

    # Clean fixture must pass every check
    clean = res["fixtures"]["clean_hinged_box"]
    assert clean["passed"] is True, clean["defects"]

    # Planted defect: 100x unapplied cm scale
    bad_scale = res["fixtures"]["bad_scale_cm"]
    assert bad_scale["passed"] is False
    failed_names = {c["name"] for c in bad_scale["checks"] if not c["passed"]}
    assert {"unit_scale", "metre_bounds"} <= failed_names

    # Planted defect: Z-up + floating
    bad_axes = res["fixtures"]["bad_axes_zup"]
    assert bad_axes["passed"] is False
    failed_axes = {c["name"] for c in bad_axes["checks"] if not c["passed"]}
    assert "axes_and_grounding" in failed_axes

    # Planted defect: off-axis & out-of-box door pivot
    bad_piv = res["fixtures"]["bad_pivot_off_axis"]
    assert bad_piv["passed"] is False
    failed_piv = {c["name"] for c in bad_piv["checks"] if not c["passed"]}
    assert "part_pivots" in failed_piv
    assert len(bad_piv["metrics"]["pivotAxisViolations"]) == 1

    # All three real models are inspected
    require_real_models()
    assert set(res["real"].keys()) == {"stall", "robot", "boombox"}


def test_product_pipeline_enforces_unit_scale(tmp_path: Path):
    """Verify delivery_audit reports scalePivots and game_asset._check_geometry blocks non-unit scale."""
    ped_p, ped_f, ped_n, ped_u = make_box_mesh((0.8, 1.0, 0.4), (0.0, 0.5, 0.0))
    scaled_glb = write_glb_parts(
        tmp_path / "scaled.glb",
        [{"name": "Pedestal", "positions": ped_p, "faces": ped_f, "normals": ped_n, "uvs": ped_u, "scale": [2.0, 2.0, 2.0]}],
    )
    rep = audit_delivery(scaled_glb)
    assert "scalePivots" in rep
    assert rep["scalePivots"]["passed"] is False
    assert any("尺度与轴心" in w for w in rep["warnings"])

    with pytest.raises(Problem) as exc_info:
        _check_geometry(rep, rep)
    assert exc_info.value.status == 422
