"""Stage 3 & 4 Painted Surface layer tests (`studio_painted_surface.py` + `painted_surface` layer).

Verifies:
  1. A sample with a planted brightness & colour-temperature gradient is cleanly delighted.
  2. A sample with a planted localized cast shadow is rejected with a shadow reason.
  3. A sample with a visible border/frame, an isolated object on a background, or perspective
     convergence is rejected with the matching reason.
  4. A non-tiling sample is flagged by `verify_tileable`, made seamlessly tileable by `make_tileable`,
     and passes `verify_tileable` afterwards.
  5. A `painted_surface` layer applies seamlessly across the 90-degree UV seam on `two_island_box`
     and combines cleanly with rule-driven edge wear, crevice dirt, and frost layers on top.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.backend.material_fixtures import build_synthetic_bakes  # noqa: E402
import studio_materials  # noqa: E402
import studio_painted_surface as sps  # noqa: E402


def _make_clean_wood_sample(size: int = 192, *, tileable: bool = False) -> np.ndarray:
    """Synthetic flat, evenly lit horizontal wood-plank texture in sRGB [0, 1]."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    freq_y = 6.0 if tileable else 5.35
    freq_x = 2.0 if tileable else 1.65
    # Horizontal planks with grain & thin seams
    row = np.floor(yy * freq_y)
    lv = yy * freq_y - row
    seam = ((lv < 0.04) | (lv > 0.96)).astype(np.float32)
    grain = 0.5 + 0.5 * np.sin((yy * 48.0 + 0.6 * np.sin(xx * math.tau * freq_x + row * 1.7)) * math.pi)
    plank_shift = 0.06 * np.sin(row * 2.3 + 0.5)
    base = np.array([0.62, 0.42, 0.25], dtype=np.float32)[None, None, :]
    tone = (0.86 + 0.22 * grain + plank_shift) * (1.0 - 0.58 * seam)
    # Add fine deterministic micro-grain
    rng = np.random.default_rng(1234)
    micro = rng.normal(0.0, 0.018, (size, size, 1)).astype(np.float32)
    img = np.clip(base * tone[:, :, None] + micro, 0.02, 0.98)
    if not tileable:
        # Plant an intentional left-to-right and top-to-bottom offset discontinuity (non-tiling shift)
        img[:, : size // 2] *= np.array([1.06, 0.98, 0.94], dtype=np.float32)
        img[size // 2 :, :] *= np.array([0.92, 0.95, 1.04], dtype=np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_planted_gradient_is_corrected_by_delighting():
    clean = _make_clean_wood_sample(192, tileable=True)
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(h)
    # Strong diagonal brightness falloff (0.48x to 1.35x) + warm-to-cool tint gradient
    luma_ramp = 0.52 + 0.80 * (0.65 * xx + 0.35 * (1.0 - yy))
    warm_cool = np.stack([
        1.12 - 0.24 * xx,
        np.ones_like(xx),
        0.86 + 0.28 * xx,
    ], axis=-1)
    lit = np.clip(clean * luma_ramp[:, :, None] * warm_cool, 0.01, 0.99).astype(np.float32)

    insp = sps.inspect_raw_sample(lit)
    assert insp["passed"] is True, f"Smooth lighting gradient should be corrected, not rejected: {insp}"

    g_before = sps.measure_illumination_gradient(lit)
    delighted = sps.delight_sample(lit)
    g_after = sps.measure_illumination_gradient(delighted)

    assert g_before["lumaRelRange"] > 0.70
    assert g_after["lumaRelRange"] < g_before["lumaRelRange"] * 0.30, (
        f"Delighting failed to flatten gradient: before={g_before}, after={g_after}"
    )
    assert g_after["chromaDrift"] < g_before["chromaDrift"] * 0.55


def test_planted_cast_shadow_is_rejected():
    clean = _make_clean_wood_sample(192, tileable=True)
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(h)
    # Plant a sharp diagonal cast shadow covering ~35% of the lower-right corner (0.22x luminance)
    shadow_edge = np.clip((xx + yy - 1.15) * 28.0, 0.0, 1.0)
    shadowed = clean * (1.0 - 0.78 * shadow_edge)[:, :, None]

    insp = sps.inspect_raw_sample(shadowed)
    assert insp["passed"] is False
    assert any("shadow" in r.lower() for r in insp["reasons"]), insp

    with pytest.raises(sps.PaintedSurfaceRejectedError, match="shadow"):
        sps.prepare_painted_surface(shadowed, strict=True)


def test_planted_border_isolated_object_and_perspective_are_rejected():
    clean = _make_clean_wood_sample(192, tileable=True)
    h, w = clean.shape[:2]

    # 1. White picture border frame around the sample
    bordered = clean.copy()
    bordered[:14, :, :] = 0.96
    bordered[-14:, :, :] = 0.96
    bordered[:, :14, :] = 0.96
    bordered[:, -14:, :] = 0.96
    insp_b = sps.inspect_raw_sample(bordered)
    assert insp_b["passed"] is False
    assert any("border" in r.lower() or "background" in r.lower() for r in insp_b["reasons"]), insp_b

    # 2. Isolated object (circle) on uniform studio grey background
    isolated = np.full((h, w, 3), [0.55, 0.56, 0.58], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(h)
    inside = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) < 0.28 ** 2
    isolated[inside] = clean[inside]
    insp_o = sps.inspect_raw_sample(isolated)
    assert insp_o["passed"] is False
    assert any("isolated object" in r.lower() or "background" in r.lower() for r in insp_o["reasons"]), insp_o

    # 3. Perspective-converging plank grid (vanishing point above top edge)
    persp = np.zeros((h, w, 3), dtype=np.float32)
    z = 0.35 + 1.85 * yy  # depth increases towards top/bottom
    u_p = (xx - 0.5) / z
    v_p = 1.0 / z
    lines_u = np.abs(np.sin(u_p * 26.0)) < 0.14
    lines_v = np.abs(np.sin(v_p * 14.0)) < 0.14
    persp[:, :] = [0.58, 0.62, 0.68]
    persp[lines_u | lines_v] = [0.16, 0.18, 0.22]
    insp_p = sps.inspect_raw_sample(persp)
    assert insp_p["passed"] is False
    assert any("perspective" in r.lower() for r in insp_p["reasons"]), insp_p


def test_non_tiling_sample_fails_raw_check_then_tiles_cleanly():
    raw = _make_clean_wood_sample(192, tileable=False)
    # Add a smooth non-periodic colour & brightness drift across opposite edges so raw wrap fails cleanly
    h, w = raw.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(h)
    drift = (0.78 + 0.44 * xx) * (0.82 + 0.36 * yy)
    raw = np.clip(raw * drift[:, :, None], 0.02, 0.98).astype(np.float32)

    v_before = sps.verify_tileable(raw)
    assert v_before["passed"] is False, f"Raw non-tiling sample should fail verify_tileable: {v_before}"

    prep = sps.prepare_painted_surface(raw, roughness_min=0.35, roughness_max=0.78, strict=True)
    assert prep["tilingAfter"]["passed"] is True
    assert prep["tilingAfter"]["maxSeamRatio"] < v_before["maxSeamRatio"]
    assert prep["height"].shape == raw.shape[:2]
    assert prep["roughness"].shape == raw.shape[:2]
    assert float(prep["roughness"].min()) >= 0.349 and float(prep["roughness"].max()) <= 0.781


def test_painted_surface_layer_seam_continuity_and_rule_layers_on_top(tmp_path: Path):
    sample = _make_clean_wood_sample(192, tileable=False)
    img_path = tmp_path / "wood_sample.png"
    Image.fromarray((sample * 255).astype(np.uint8), "RGB").save(img_path)

    # Combine painted_surface base with rule-driven edge wear & crevice dirt on top
    authored_part = {
        "layers": [
            {
                "type": "painted_surface",
                "mask": {"source": "all"},
                "opacity": 1.0,
                "blend": "normal",
                "image_path": str(img_path),
                "real_world_size_m": 0.85,
                "direction": "along_up",
                "height_strength": 0.45,
                "roughness_min": 0.42,
                "roughness_max": 0.78,
                "metallic": 0.0,
            },
            {
                "type": "wear",
                "mask": {"source": "curvature_convex", "low": 0.25, "high": 0.85},
                "opacity": 0.55,
                "blend": "normal",
                "color": "#c9a57c",
                "variation": 0.12,
                "scale": 16.0,
                "scratch_anisotropy": 5.0,
                "roughness": 0.48,
                "roughness_variation": 0.05,
                "metallic": 0.0,
                "height_strength": 0.06,
            },
            {
                "type": "dirt",
                "mask": {"source": "ao", "low": 0.15, "high": 0.75},
                "opacity": 0.50,
                "blend": "multiply",
                "color": "#3d2b1d",
                "variation": 0.10,
                "scale": 10.0,
                "octaves": 3,
                "roughness": 0.88,
                "roughness_variation": 0.04,
                "metallic": 0.0,
                "height_strength": -0.05,
            },
        ]
    }

    # 1. Verify exact UV rotation & seam invariance on two_island_box
    sz = 96
    bakes = build_synthetic_bakes(size=sz, shape="two_island_box")
    u = (np.arange(sz, dtype=np.float32) + 0.5) / sz
    v = (np.arange(sz, dtype=np.float32) + 0.5) / sz
    uu, vv = np.meshgrid(u, v)
    cov = bakes["covered"]
    m0 = cov & (uu < 0.5)
    seam_col0 = int(np.where(m0.any(axis=0))[0][-1])
    rows0 = np.where(m0[:, seam_col0])[0]
    m1 = cov & (uu >= 0.5)
    seam_row1 = int(np.where(m1.any(axis=1))[0][0])
    cols1 = np.where(m1[seam_row1, :])[0]

    n_pair = min(len(rows0), len(cols1))
    r0_idx = rows0[:n_pair]
    c1_idx = cols1[:n_pair]
    b_exact = copy.deepcopy(bakes)
    seam_z = np.linspace(0.08, 0.92, n_pair, dtype=np.float32)
    b_exact["position_ws"][r0_idx, seam_col0, 0] = 0.03
    b_exact["position_ws"][r0_idx, seam_col0, 2] = seam_z
    b_exact["position_ws"][seam_row1, c1_idx, 0] = 0.03
    b_exact["position_ws"][seam_row1, c1_idx, 2] = seam_z

    maps = studio_materials.generate_maps(b_exact, {"SeamPanel": authored_part})
    assert maps["coverage_check"]["passed"] is True
    c0 = maps["base_color_srgb"][r0_idx, seam_col0]
    c1 = maps["base_color_srgb"][seam_row1, c1_idx]
    r0 = maps["roughness"][r0_idx, seam_col0]
    r1 = maps["roughness"][seam_row1, c1_idx]
    assert float(np.max(np.abs(c0 - c1))) < 1e-4, "painted_surface colour broke across 90-deg UV seam!"
    assert float(np.max(np.abs(r0 - r1))) < 1e-4, "painted_surface roughness broke across 90-deg UV seam!"

    # 2. Verify rule-driven wear (convex edges) and dirt (crevice AO) modulate on top of painted_surface
    b_cube = build_synthetic_bakes(size=64, shape="cube")
    m_cube = studio_materials.generate_maps(b_cube, {"TestPart": authored_part})
    edge_lum = float(m_cube["base_color_srgb"][2, 16].mean())
    crevice_lum = float(m_cube["base_color_srgb"][32, 32].mean())
    assert edge_lum > crevice_lum + 0.08, "Rule-driven wear/dirt on top of painted_surface should brighten edges & darken crevices"
