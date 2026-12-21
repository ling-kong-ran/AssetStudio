"""Stage 3 & 4 Material Vocabulary & Test-Fixture Verification (`test_material_library.py`).

Verifies the AUTHORED, NOT PICKED architecture:
  - ZERO ready-made stacks exist in `core_daemon/data/materials.json` or product code
  - Every layer type and mask source in `core_daemon/data/materials.json` is strictly validated
    (missing parameters raise explicit errors; no silent defaults)
  - Every layer type renders valid, finite, deterministic maps on its own
  - Every test fixture under `tests/backend/fixtures/material_stacks.json` validates strictly and
    renders non-flat maps with 100% UV coverage
  - Local material compositing and proximity masking works cleanly
"""

from __future__ import annotations

import json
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
from tests.backend.material_fixtures import build_fixture_part, list_fixture_names  # noqa: E402


EXPECTED_LAYER_TYPES = {
    "base", "noise", "brush", "grain", "planks", "weave", "stripes",
    "panels", "trim", "wear", "dirt", "cracks", "masonry",
    "pebble", "emission", "transmission", "painted_surface",
}
EXPECTED_MASK_SOURCES = {
    "all", "curvature_convex", "curvature_concave", "ao", "thickness",
    "normal_up", "normal_dir", "height_gradient", "noise_3d", "cells_3d",
    "part_id", "edge_band", "near_part", "near_material",
}


def test_product_ships_vocabulary_only_and_zero_ready_stacks():
    raw_vocab = json.loads(studio_materials.default_vocabulary_path().read_text(encoding="utf-8"))
    assert "stacks" not in raw_vocab, "Product materials.json must NOT contain ready-made stacks!"
    assert "presets" not in raw_vocab
    assert set(raw_vocab["layer_types"].keys()) == EXPECTED_LAYER_TYPES
    assert set(raw_vocab["mask_sources"].keys()) == EXPECTED_MASK_SOURCES

    # Product module must not expose named-stack selection or auto-assignment helpers
    assert not hasattr(studio_materials, "list_stacks")
    assert not hasattr(studio_materials, "get_stack")
    assert not hasattr(studio_materials, "infer_stack_id")
    assert not hasattr(studio_materials, "auto_assign_materials")


def _sample_layer_for_type(ltype: str, sample_img: Path) -> dict:
    common = {"type": ltype, "mask": {"source": "all"}, "opacity": 1.0, "blend": "normal"}
    if ltype == "base":
        return {**common, "color": "#6b8299", "roughness": 0.45, "metallic": 0.2, "height_strength": 0.0}
    if ltype == "noise":
        return {**common, "color": "#7b848e", "secondary_color": "#4f5660", "variation": 0.22, "scale": 10.0, "octaves": 4, "roughness": 0.55, "roughness_variation": 0.08, "metallic": 0.1, "height_strength": 0.22}
    if ltype == "brush":
        return {**common, "color": "#4e7c5a", "secondary_color": "#2b4d34", "variation": 0.24, "scale": 9.0, "direction": "along_up", "roughness": 0.72, "roughness_variation": 0.08, "metallic": 0.0, "height_strength": 0.18}
    if ltype == "grain":
        return {**common, "color": "#9b6b43", "secondary_color": "#6b4324", "variation": 0.24, "scale": 14.0, "ring_freq": 8.0, "anisotropy": 6.0, "direction": "along_up", "roughness": 0.62, "roughness_variation": 0.08, "metallic": 0.0, "height_strength": 0.26}
    if ltype == "planks":
        return {**common, "color": "#9b6b43", "secondary_color": "#6e4628", "variation": 0.22, "plank_width": 0.16, "plank_length": 0.65, "grain_scale": 10.0, "seam_width": 0.045, "direction": "along_up", "roughness": 0.68, "roughness_variation": 0.09, "metallic": 0.0, "height_strength": 0.38}
    if ltype == "weave":
        return {**common, "color": "#b89f7d", "secondary_color": "#846d4f", "variation": 0.18, "thread_freq": 28.0, "direction": "along_up", "roughness": 0.86, "roughness_variation": 0.06, "metallic": 0.0, "height_strength": 0.28}
    if ltype == "stripes":
        return {**common, "color": "#e6b520", "secondary_color": "#22252b", "variation": 0.10, "stripe_width": 0.12, "duty": 0.5, "direction": 45.0, "weave_freq": 0.0, "roughness": 0.46, "roughness_variation": 0.06, "metallic": 0.25, "height_strength": 0.12}
    if ltype == "panels":
        return {**common, "color": "#5e7694", "secondary_color": "#3b4c63", "variation": 0.18, "panel_size": 0.32, "seam_width": 0.032, "rivet_spacing": 0.085, "rivet_radius": 0.012, "sub_split": 0.55, "vent_chance": 0.16, "roughness": 0.42, "roughness_variation": 0.07, "metallic": 0.65, "height_strength": 0.52}
    if ltype == "trim":
        return {**common, "color": "#e2b22c", "variation": 0.14, "direction": "along_horizontal", "band": [0.55, 0.85], "border_dark": 0.03, "roughness": 0.42, "roughness_variation": 0.05, "metallic": 0.35, "height_strength": 0.16}
    if ltype == "wear":
        return {**common, "color": "#c6d2de", "variation": 0.15, "scale": 18.0, "scratch_anisotropy": 6.0, "roughness": 0.30, "roughness_variation": 0.06, "metallic": 0.85, "height_strength": 0.10}
    if ltype == "dirt":
        return {**common, "color": "#3c342e", "variation": 0.14, "scale": 10.0, "octaves": 3, "roughness": 0.88, "roughness_variation": 0.05, "metallic": 0.05, "height_strength": -0.06}
    if ltype == "cracks":
        return {**common, "color": "#8cd4f5", "secondary_color": "#246da8", "variation": 0.25, "scale": 7.0, "crack_width": 0.10, "warp": 0.35, "mode": "cracks", "roughness": 0.22, "roughness_variation": 0.06, "metallic": 0.0, "height_strength": 0.32}
    if ltype == "masonry":
        return {**common, "color": "#9c4b39", "secondary_color": "#b8b0a2", "variation": 0.20, "brick_width": 0.22, "brick_height": 0.08, "mortar_width": 0.07, "direction": "along_horizontal", "roughness": 0.82, "roughness_variation": 0.06, "metallic": 0.0, "height_strength": 0.45}
    if ltype == "pebble":
        return {**common, "color": "#7c5234", "secondary_color": "#4f311c", "variation": 0.20, "scale": 26.0, "roughness": 0.64, "roughness_variation": 0.08, "metallic": 0.0, "height_strength": 0.32}
    if ltype == "emission":
        return {**common, "color": "#38c8ff", "strength": 4.2, "pattern_mode": "screen_grid", "grid_scale": 12.0, "scanlines": 28.0, "roughness": 0.22, "metallic": 0.1, "height_strength": 0.08}
    if ltype == "transmission":
        return {**common, "color": "#7ecdf2", "transmission": 0.72, "ior": 1.31, "thickness_scale": 1.2, "attenuation_color": "#2672ad", "attenuation_distance": 0.45, "roughness": 0.14, "metallic": 0.0, "height_strength": 0.12}
    if ltype == "painted_surface":
        return {**common, "image_path": str(sample_img), "real_world_size_m": 0.8, "direction": "along_up", "height_strength": 0.35, "roughness_min": 0.35, "roughness_max": 0.75, "metallic": 0.0}
    raise AssertionError(ltype)


def test_every_layer_type_validates_strictly_and_renders_cleanly(tmp_path: Path):
    # Create a clean flat tileable sample for painted_surface
    sz = 96
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / sz
    pat = 0.55 + 0.12 * np.sin(yy * 6.0 * np.pi * 2.0) + 0.05 * np.cos(xx * 4.0 * np.pi * 2.0)
    rgb = np.stack([pat * 0.9, pat * 0.7, pat * 0.5], axis=-1)
    sample_img = tmp_path / "flat_sample.png"
    Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), "RGB").save(sample_img)

    bakes = build_synthetic_bakes(size=48, shape="cube")
    cov = bakes["covered"]
    vocab = studio_materials.load_vocabulary()

    for ltype in sorted(EXPECTED_LAYER_TYPES):
        layer = _sample_layer_for_type(ltype, sample_img)
        # Missing any single required parameter MUST raise ValueError naming it
        for req_param in vocab["layer_types"][ltype]["params"]:
            broken = dict(layer)
            del broken[req_param]
            with pytest.raises(ValueError, match=req_param):
                studio_materials.validate_authored_layer(broken, part_name="TestPart", layer_index=0)

        maps = studio_materials.generate_maps(bakes, {"TestPart": {"layers": [layer]}})
        assert maps["coverage_check"]["passed"] is True
        for key in ("base_color_linear", "base_color_srgb", "normal", "roughness", "metallic", "ao"):
            arr = maps[key][cov]
            assert np.all(np.isfinite(arr)), f"{ltype}: non-finite in {key}"
            assert float(arr.min()) >= -1e-4 and float(arr.max()) <= 1.0 + 1e-4


def test_all_test_fixtures_validate_and_render_non_flat():
    bakes = build_synthetic_bakes(size=48, shape="cube")
    cov = bakes["covered"]
    names = list_fixture_names()
    assert len(names) >= 30
    for name in names:
        part = build_fixture_part(name)
        maps = studio_materials.generate_maps(bakes, {"TestPart": part})
        assert maps["coverage_check"]["passed"] is True, f"{name}: coverage failed"
        bc_std = float(maps["base_color_srgb"][cov].std())
        r_std = float(maps["roughness"][cov].std())
        n_std = float(maps["normal"][cov, :2].std())
        assert (bc_std > 0.006) or (r_std > 0.006) or (n_std > 0.004), f"{name} is flat"


def test_map_generation_is_deterministic():
    bakes = build_synthetic_bakes(size=48, shape="cube")
    plan = {"TestPart": build_fixture_part("metal_armour_panel", color_overrides=["#5e7694", "#3b4c63", "#b8c6d8"])}
    m1 = studio_materials.generate_maps(bakes, plan)
    m2 = studio_materials.generate_maps(bakes, plan)
    for k in ("base_color_linear", "base_color_srgb", "normal", "roughness", "metallic", "ao"):
        assert np.array_equal(m1[k], m2[k]), f"Non-deterministic output in {k}"


def test_explicit_proximity_layers_and_emission():
    bakes = build_synthetic_bakes(size=64, shape="ice_and_metal")
    metal_part = build_fixture_part("metal_armour_panel", color_overrides=["#5a7394", "#2f3d52", "#c4d2e0"])
    # Add an explicit noise layer driven by `near_part: ["IceShard"]`
    metal_part["layers"].append({
        "type": "noise",
        "mask": {"source": "near_part", "parts": ["IceShard"], "low": 0.15, "high": 0.85},
        "opacity": 0.85,
        "blend": "normal",
        "color": "#e8f6ff",
        "secondary_color": "#ffffff",
        "variation": 0.14,
        "scale": 22.0,
        "octaves": 3,
        "roughness": 0.50,
        "roughness_variation": 0.08,
        "metallic": 0.0,
        "height_strength": 0.18,
    })
    ice_part = build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])
    maps = studio_materials.generate_maps(bakes, {"MetalPlate": metal_part, "IceShard": ice_part})
    assert maps["uses_transmission"] is True
    assert maps["uses_volume"] is True
    assert maps["uses_emission"] is True

    metal_m = bakes["part_id"] == 0
    x = bakes["position_ws"][:, :, 0]
    near_ice = metal_m & (x > -0.15)
    far_ice = metal_m & (x < -0.75)
    assert float(maps["base_color_srgb"][near_ice].mean()) > float(maps["base_color_srgb"][far_ice].mean()) + 0.08
    assert float(maps["metallic"][near_ice].mean()) < float(maps["metallic"][far_ice].mean()) - 0.05


def test_material_fields_are_independent_of_part_names_and_tags():
    part = build_fixture_part("wood_plank")
    part["seed"] = 41
    old = build_synthetic_bakes(size=48, shape="cube", part_names=["a"])
    new = build_synthetic_bakes(size=48, shape="cube", part_names=["arbitrary"])
    a = studio_materials.generate_maps(old, {"a": part})
    b = studio_materials.generate_maps(new, {"arbitrary": {**part, "tags": ["emissive", "glow"]}})
    for key in ("base_color_linear", "normal", "roughness", "metallic"):
        np.testing.assert_array_equal(a[key], b[key])
    c = studio_materials.generate_maps(old, {"a": {**part, "seed": 42}})
    assert not np.array_equal(a["base_color_linear"], c["base_color_linear"])
