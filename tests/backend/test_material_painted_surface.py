"""Painted surface samples: lighting is removed, unusable pictures are refused, the rest tiles and layers cleanly."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from material_fixtures import build_synthetic_bakes, layer, seam_bakes
import studio_materials
import studio_painted_surface as sps

SIZE = 192
Y, X = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE


def _wood(*, tileable: bool) -> np.ndarray:
    """Flat, evenly lit horizontal planks in sRGB; the non-tiling sample has a step in the middle and cut planks."""
    frequency_y, frequency_x = (6.0, 2.0) if tileable else (5.35, 1.65)
    row = np.floor(Y * frequency_y)
    height = Y * frequency_y - row
    seam = (height < 0.04) | (height > 0.96)
    grain = 0.5 + 0.5 * np.sin((Y * 48.0 + 0.6 * np.sin(X * 2 * np.pi * frequency_x + row * 1.7)) * np.pi)
    tone = (0.86 + 0.22 * grain + 0.06 * np.sin(row * 2.3 + 0.5)) * (1.0 - 0.58 * seam)
    noise = np.random.default_rng(1234).normal(0.0, 0.018, (SIZE, SIZE, 1))
    image = np.clip([0.62, 0.42, 0.25] * tone[..., None] + noise, 0.02, 0.98)
    if not tileable:
        image[:, : SIZE // 2] *= [1.06, 0.98, 0.94]
        image[SIZE // 2 :] *= [0.92, 0.95, 1.04]
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def test_smooth_lighting_gradient_is_removed() -> None:
    ramp = 0.52 + 0.80 * (0.65 * X + 0.35 * (1.0 - Y))
    tint = np.stack([1.12 - 0.24 * X, np.ones_like(X), 0.86 + 0.28 * X], axis=-1)
    lit = np.clip(_wood(tileable=True) * ramp[..., None] * tint, 0.01, 0.99)
    assert sps.inspect_raw_sample(lit)["passed"] is True
    before, after = sps.measure_illumination_gradient(lit), sps.measure_illumination_gradient(sps.delight_sample(lit))
    assert before["lumaRelRange"] > 0.70
    assert after["lumaRelRange"] < before["lumaRelRange"] * 0.30
    assert after["chromaDrift"] < before["chromaDrift"] * 0.55


def _cast_shadow() -> np.ndarray:
    return _wood(tileable=True) * (1.0 - 0.78 * np.clip((X + Y - 1.15) * 28.0, 0.0, 1.0))[..., None]


def _framed() -> np.ndarray:
    image = np.full((SIZE, SIZE, 3), 0.96, np.float32)
    image[14:-14, 14:-14] = _wood(tileable=True)[14:-14, 14:-14]
    return image


def _object_on_grey() -> np.ndarray:
    inside = (X - 0.5) ** 2 + (Y - 0.5) ** 2 < 0.28 ** 2
    return np.where(inside[..., None], _wood(tileable=True), np.float32([0.55, 0.56, 0.58]))


def _receding_floor() -> np.ndarray:
    depth = 0.35 + 1.85 * Y
    lines = (np.abs(np.sin((X - 0.5) / depth * 26.0)) < 0.14) | (np.abs(np.sin(14.0 / depth)) < 0.14)
    return np.where(lines[..., None], np.float32([0.16, 0.18, 0.22]), np.float32([0.58, 0.62, 0.68]))


@pytest.mark.parametrize(
    "picture, reasons",
    [
        pytest.param(_cast_shadow, ("shadow",), id="cast_shadow"),
        pytest.param(_framed, ("border", "background"), id="picture_frame"),
        pytest.param(_object_on_grey, ("isolated object", "background"), id="isolated_object"),
        pytest.param(_receding_floor, ("perspective",), id="perspective"),
    ],
)
def test_unusable_picture_is_refused_with_the_reason(picture, reasons: tuple[str, ...]) -> None:
    sample = picture()
    inspection = sps.inspect_raw_sample(sample)
    assert inspection["passed"] is False
    assert any(word in line.lower() for line in inspection["reasons"] for word in reasons), inspection["reasons"]
    with pytest.raises(sps.PaintedSurfaceRejectedError, match="(?i)" + "|".join(reasons)):
        sps.prepare_painted_surface(sample, strict=True)


def test_non_tiling_sample_is_made_tileable() -> None:
    raw = np.clip(_wood(tileable=False) * ((0.78 + 0.44 * X) * (0.82 + 0.36 * Y))[..., None], 0.02, 0.98)
    before = sps.verify_tileable(raw)
    assert before["passed"] is False
    prepared = sps.prepare_painted_surface(raw, roughness_min=0.35, roughness_max=0.78, strict=True)
    assert prepared["tilingAfter"]["passed"] is True
    assert prepared["tilingAfter"]["maxSeamRatio"] < before["maxSeamRatio"]
    assert prepared["height"].shape == prepared["roughness"].shape == raw.shape[:2]
    assert prepared["roughness"].min() >= 0.349 and prepared["roughness"].max() <= 0.781


def test_painted_surface_crosses_a_turned_uv_seam_and_takes_layers_on_top(tmp_path: Path) -> None:
    image = tmp_path / "wood.png"
    Image.fromarray(np.uint8(_wood(tileable=False) * 255)).save(image)
    part = {"layers": [
        layer("painted_surface", image_path=str(image), real_world_size_m=0.85, direction="along_up", height_strength=0.45,
              roughness_min=0.42, roughness_max=0.78, metallic=0.0),
        layer("wear", mask={"source": "curvature_convex", "low": 0.25, "high": 0.85}, opacity=0.55, color="#c9a57c",
              variation=0.12, scale=16.0, scratch_anisotropy=5.0, roughness=0.48, roughness_variation=0.05, metallic=0.0,
              height_strength=0.06),
        layer("dirt", mask={"source": "ao", "low": 0.15, "high": 0.75}, opacity=0.50, blend="multiply", color="#3d2b1d",
              variation=0.10, scale=10.0, octaves=3, roughness=0.88, roughness_variation=0.04, metallic=0.0,
              height_strength=-0.05),
    ]}
    bakes, left, right = seam_bakes(96, 0.03)
    maps = studio_materials.generate_maps(bakes, {"SeamPanel": part})
    assert maps["coverage_check"]["passed"] is True
    for name in ("base_color_srgb", "roughness"):
        assert np.abs(maps[name][left] - maps[name][right]).max() < 1e-4, name

    # Worn convex edges are brighter than the dirty groove.
    colour = studio_materials.generate_maps(build_synthetic_bakes(64, "cube"), {"TestPart": part})["base_color_srgb"]
    assert colour[2, 16].mean() > colour[32, 32].mean() + 0.08
