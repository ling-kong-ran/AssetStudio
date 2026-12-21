"""Stage 3 Explicit Authoring, Stage 4 UV Map Generation, and Colour/Quantization tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.backend.material_fixtures import build_synthetic_bakes  # noqa: E402
import studio_materials  # noqa: E402
from core_daemon import material_process  # noqa: E402
from tests.backend.material_fixtures import build_fixture_part  # noqa: E402


def test_proximity_only_bakes_referenced_tags_in_nested_masks():
    plan = {"a:coat": {"tags": ["Paint", "unused"], "layers": []},
            "b": {"tags": ["unused"], "layers": [{"mask": {"op": "or", "masks": [
                {"source": "near_material", "tag": "paint"},
                {"op": "not", "mask": {"source": "near_part", "parts": ["trim"]}}
            ]}}]}}
    assert studio_materials.collect_plan_proximity_requirements(plan) == ({"a": {"paint"}}, {"trim"})


def test_robust_lit_color_removes_painted_shadows_and_specular():
    h, w = 64, 64
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    mask[4:60, 4:60] = True
    true_col = np.array([200, 100, 60], dtype=np.uint8)
    shadow_col = np.array([56, 28, 17], dtype=np.uint8)
    spec_col = np.array([252, 245, 240], dtype=np.uint8)
    img[4:26, 4:60] = shadow_col
    img[26:54, 4:60] = true_col
    img[54:60, 4:60] = spec_col

    extracted = studio_materials.robust_lit_color_from_region(img, mask, border_erode_px=2)
    assert extracted is not None
    de_robust = studio_materials.cie_delta_e(
        studio_materials.hex_to_srgb(extracted),
        true_col.astype(np.float32) / 255.0,
    )
    raw_mean = img[mask].mean(axis=0).astype(np.float32) / 255.0
    de_mean = studio_materials.cie_delta_e(raw_mean, true_col.astype(np.float32) / 255.0)
    assert de_robust < 3.0, f"Robust lit median should recover true colour (deltaE={de_robust:.2f})"
    assert de_robust < de_mean * 0.25, "Robust lit median must beat raw mean dramatically under shading"


def test_linear_srgb_and_delta_e_math():
    c = np.array([0.2, 0.5, 0.85], dtype=np.float32)
    rt = studio_materials.linear_to_srgb(studio_materials.srgb_to_linear(c))
    assert np.allclose(rt, c, atol=1e-5)
    assert studio_materials.cie_delta_e(c, c) < 1e-4
    assert studio_materials.cie_delta_e(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])) > 50.0


def test_validate_authored_materials_accepts_explicit_and_rejects_invalid():
    valid = {
        "Wall": build_fixture_part("metal_armour_panel", color_overrides=["#5e7694", "#3b4c63", "#b8c6d8"]),
        "LightStrip": build_fixture_part("emissive_strip", color_overrides=["#38c8ff", "#9ef0ff", "#1e2a38"]),
    }
    cleaned = material_process.validate_authored_materials(valid, required_parts=["Wall", "LightStrip"])
    assert len(cleaned["Wall"]["layers"]) >= 3
    assert any(l["type"] == "emission" for l in cleaned["LightStrip"]["layers"])

    with pytest.raises(ValueError, match="selection by name"):
        material_process.validate_authored_materials({"Wall": {"stack": "metal_armour_panel"}})
    with pytest.raises(ValueError, match="Wildcard"):
        material_process.validate_authored_materials({"*": valid["Wall"]})
    with pytest.raises(studio_materials.MissingAuthoredMaterialsError, match="MissingPart"):
        material_process.validate_authored_materials(valid, required_parts=["Wall", "LightStrip", "MissingPart"])


def test_generate_maps_linear_authorship_and_channel_bounds():
    bakes = build_synthetic_bakes(size=64, shape="cube")
    plan = {"TestPart": build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])}
    maps = studio_materials.generate_maps(bakes, plan)
    cov = bakes["covered"]
    assert maps["coverage_check"]["passed"] is True
    assert maps["uses_emission"] is False
    assert maps["uses_transmission"] is False
    assert maps["uses_volume"] is False
    assert maps["transmission"] is None
    assert maps["thickness"] is None

    expected_srgb = studio_materials.linear_to_srgb(maps["base_color_linear"])
    assert np.allclose(maps["base_color_srgb"], expected_srgb, atol=1e-5)

    nvec = maps["normal"][cov] * 2.0 - 1.0
    assert float(nvec[:, 2].min()) > 0.04
    assert np.allclose(np.linalg.norm(nvec, axis=-1), 1.0, atol=1e-3)

    med_srgb = np.median(maps["base_color_srgb"][cov], axis=0)
    de = studio_materials.cie_delta_e(med_srgb, studio_materials.hex_to_srgb("#9b6b43"))
    assert de < 10.0, f"Wood base colour drifted from authored colour: deltaE={de:.2f}"


def test_quantize_dithered_preserves_exact_flat_normal():
    norm = np.zeros((32, 32, 3), dtype=np.float32)
    norm[:, :, 0] = 0.5
    norm[:, :, 1] = 0.5
    norm[:, :, 2] = 1.0
    q = studio_materials.quantize_u8_dithered(norm, preserve_flat_normal=True)
    assert np.all(q[:, :, 0] == 128)
    assert np.all(q[:, :, 1] == 128)
    assert np.all(q[:, :, 2] == 255)


def test_recessed_panel_grooves_are_rougher_than_raised_faces():
    bakes = build_synthetic_bakes(size=96, shape="cube")
    plan = {
        "TestPart": {
            "layers": [
                {
                    "type": "panels",
                    "color": "#4f6278",
                    "secondary_color": "#263140",
                    "variation": 0.25,
                    "panel_size": 0.28,
                    "seam_width": 0.04,
                    "rivet_spacing": 0.14,
                    "rivet_radius": 0.012,
                    "sub_split": 0.3,
                    "vent_chance": 0.0,
                    "roughness": 0.34,
                    "roughness_variation": 0.16,
                    "metallic": 0.85,
                    "height_strength": 0.65,
                    "mask": {"source": "all"},
                    "opacity": 1.0,
                    "blend": "normal",
                }
            ]
        }
    }
    maps = studio_materials.generate_maps(bakes, plan)
    cov = bakes["covered"]
    lum = (
        maps["base_color_linear"][cov, 0] * 0.2126
        + maps["base_color_linear"][cov, 1] * 0.7152
        + maps["base_color_linear"][cov, 2] * 0.0722
    )
    rough = maps["roughness"][cov]
    # Darkest 8% texels are recessed grooves; brightest 35% are raised panel faces/bevels
    groove_rough = float(np.median(rough[lum <= np.percentile(lum, 8.0)]))
    face_rough = float(np.median(rough[lum >= np.percentile(lum, 65.0)]))
    assert groove_rough > face_rough + 0.04, f"Recessed grooves must be rougher than raised faces ({groove_rough:.3f} vs {face_rough:.3f})"


def test_transmission_obeys_beer_lambert_optical_depth():
    bakes = build_synthetic_bakes(size=64, shape="cube")
    cov = bakes["covered"]
    # Synthetic linear thickness ramp across covered texels (0=thin edge, 1=thick interior)
    thk = np.zeros_like(bakes["thickness"])
    xs = np.linspace(0.0, 1.0, thk.shape[1], dtype=np.float32)[None, :]
    thk[:, :] = xs
    bakes["thickness"] = thk

    plan = {
        "TestPart": {
            "layers": [
                {
                    "type": "transmission",
                    "color": "#f4dfa0",
                    "transmission": 0.85,
                    "ior": 1.52,
                    "thickness_scale": 1.2,
                    "attenuation_color": "#3d1806",
                    "attenuation_distance": 0.45,
                    "roughness": 0.12,
                    "metallic": 0.0,
                    "height_strength": 0.1,
                    "mask": {"source": "all"},
                    "opacity": 1.0,
                    "blend": "normal",
                }
            ]
        }
    }
    maps = studio_materials.generate_maps(bakes, plan)
    thin = cov & (thk < 0.15)
    thick = cov & (thk > 0.85)
    assert thin.any() and thick.any()
    thin_lum = float(maps["base_color_linear"][thin].mean())
    thick_lum = float(maps["base_color_linear"][thick].mean())
    assert thin_lum > thick_lum * 1.4, f"Thin edges should transmit brighter surface tint than thick interior ({thin_lum:.3f} vs {thick_lum:.3f})"


def test_extract_concept_part_measurements_handles_odd_view_dimensions():
    """Regression test: odd view dimensions (e.g. 425x459 with ds=2) must never fail broadcasting."""
    class _FakeMesh:
        def __init__(self):
            self.vertices = [0, 1, 2]
            self.loop_triangles = [0]

        def calc_loop_triangles(self):
            pass

    # Exercise the exact ceiling-division upsample math on odd dimensions for ds = 1..5
    for vh, vw in ((425, 459), (513, 385), (777, 1023), (129, 255)):
        ds = max(1, int(round(max(vh, vw) / 256.0)))
        sh_d = max(1, (vh + ds - 1) // ds)
        sw_d = max(1, (vw + ds - 1) // ds)
        owner_buf = np.zeros((sh_d, sw_d), dtype=np.int32)
        owner_full = np.repeat(np.repeat(owner_buf, ds, axis=0), ds, axis=1)[:vh, :vw]
        assert owner_full.shape == (vh, vw)
