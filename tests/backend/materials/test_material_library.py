"""Layer types validate strictly and render finite, repeatable maps that follow the authored numbers only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from material_fixtures import build_fixture_part, build_synthetic_bakes, layer
import studio_materials

VOCABULARY = studio_materials.load_vocabulary()["layer_types"]
MAPS = ("base_color_linear", "base_color_srgb", "normal", "roughness", "metallic", "ao")
SAMPLES = {
    "base": {"color": "#6b8299", "roughness": 0.45, "metallic": 0.2, "height_strength": 0.0},
    "noise": {"color": "#7b848e", "secondary_color": "#4f5660", "variation": 0.22, "scale": 10.0, "octaves": 4,
              "roughness": 0.55, "roughness_variation": 0.08, "metallic": 0.1, "height_strength": 0.22},
    "brush": {"color": "#4e7c5a", "secondary_color": "#2b4d34", "variation": 0.24, "scale": 9.0, "direction": "along_up",
              "roughness": 0.72, "roughness_variation": 0.08, "metallic": 0.0, "height_strength": 0.18},
    "grain": {"color": "#9b6b43", "secondary_color": "#6b4324", "variation": 0.24, "scale": 14.0, "ring_freq": 8.0,
              "anisotropy": 6.0, "direction": "along_up", "roughness": 0.62, "roughness_variation": 0.08, "metallic": 0.0,
              "height_strength": 0.26},
    "planks": {"color": "#9b6b43", "secondary_color": "#6e4628", "variation": 0.22, "plank_width": 0.16, "plank_length": 0.65,
               "grain_scale": 10.0, "seam_width": 0.045, "direction": "along_up", "roughness": 0.68,
               "roughness_variation": 0.09, "metallic": 0.0, "height_strength": 0.38},
    "weave": {"color": "#b89f7d", "secondary_color": "#846d4f", "variation": 0.18, "thread_freq": 28.0,
              "direction": "along_up", "roughness": 0.86, "roughness_variation": 0.06, "metallic": 0.0, "height_strength": 0.28},
    "stripes": {"color": "#e6b520", "secondary_color": "#22252b", "variation": 0.10, "stripe_width": 0.12, "duty": 0.5,
                "direction": 45.0, "weave_freq": 0.0, "roughness": 0.46, "roughness_variation": 0.06, "metallic": 0.25,
                "height_strength": 0.12},
    "panels": {"color": "#5e7694", "secondary_color": "#3b4c63", "variation": 0.18, "panel_size": 0.32, "seam_width": 0.032,
               "rivet_spacing": 0.085, "rivet_radius": 0.012, "sub_split": 0.55, "vent_chance": 0.16, "roughness": 0.42,
               "roughness_variation": 0.07, "metallic": 0.65, "height_strength": 0.52},
    "trim": {"color": "#e2b22c", "variation": 0.14, "direction": "along_horizontal", "band": [0.55, 0.85], "border_dark": 0.03,
             "roughness": 0.42, "roughness_variation": 0.05, "metallic": 0.35, "height_strength": 0.16},
    "wear": {"color": "#c6d2de", "variation": 0.15, "scale": 18.0, "scratch_anisotropy": 6.0, "roughness": 0.30,
             "roughness_variation": 0.06, "metallic": 0.85, "height_strength": 0.10},
    "dirt": {"color": "#3c342e", "variation": 0.14, "scale": 10.0, "octaves": 3, "roughness": 0.88,
             "roughness_variation": 0.05, "metallic": 0.05, "height_strength": -0.06},
    "cracks": {"color": "#8cd4f5", "secondary_color": "#246da8", "variation": 0.25, "scale": 7.0, "crack_width": 0.10,
               "warp": 0.35, "mode": "cracks", "roughness": 0.22, "roughness_variation": 0.06, "metallic": 0.0,
               "height_strength": 0.32},
    "masonry": {"color": "#9c4b39", "secondary_color": "#b8b0a2", "variation": 0.20, "brick_width": 0.22,
                "brick_height": 0.08, "mortar_width": 0.07, "direction": "along_horizontal", "roughness": 0.82,
                "roughness_variation": 0.06, "metallic": 0.0, "height_strength": 0.45},
    "pebble": {"color": "#7c5234", "secondary_color": "#4f311c", "variation": 0.20, "scale": 26.0, "roughness": 0.64,
               "roughness_variation": 0.08, "metallic": 0.0, "height_strength": 0.32},
    "emission": {"color": "#38c8ff", "strength": 4.2, "pattern_mode": "screen_grid", "grid_scale": 12.0, "scanlines": 28.0,
                 "roughness": 0.22, "metallic": 0.1, "height_strength": 0.08},
    "transmission": {"color": "#7ecdf2", "transmission": 0.72, "ior": 1.31, "thickness_scale": 1.2,
                     "attenuation_color": "#2672ad", "attenuation_distance": 0.45, "roughness": 0.14, "metallic": 0.0,
                     "height_strength": 0.12},
    "painted_surface": {"image_path": None, "real_world_size_m": 0.8, "direction": "along_up", "height_strength": 0.35,
                        "roughness_min": 0.35, "roughness_max": 0.75, "metallic": 0.0},
}


@pytest.mark.parametrize("kind", sorted(VOCABULARY))
def test_layer_type_needs_every_parameter_and_renders_repeatable_maps(tmp_path: Path, kind: str) -> None:
    sample = layer(kind, **SAMPLES[kind])
    if kind == "painted_surface":
        v, u = np.mgrid[0:96, 0:96] / 96 * np.pi
        tone = 0.55 + 0.12 * np.sin(12 * v) + 0.05 * np.cos(8 * u)
        image = tmp_path / "flat.png"
        Image.fromarray(np.uint8(255 * tone[..., None] * [0.9, 0.7, 0.5])).save(image)
        sample["image_path"] = str(image)
    for name in ("mask", "opacity", "blend", *VOCABULARY[kind]["params"]):
        broken = {key: value for key, value in sample.items() if key != name}
        with pytest.raises(ValueError, match=name):
            studio_materials.validate_authored_layer(broken, part_name="TestPart", layer_index=0)

    bakes = build_synthetic_bakes(48, "cube")
    maps, again = (studio_materials.generate_maps(bakes, {"TestPart": {"layers": [sample]}}) for _ in range(2))
    assert maps["coverage_check"]["passed"] is True
    for name in MAPS:
        assert np.all((maps[name] >= -1e-4) & (maps[name] <= 1.0 + 1e-4)), name
        assert np.array_equal(maps[name], again[name]), name


def test_layer_near_another_part_covers_only_the_contact() -> None:
    bakes = build_synthetic_bakes(64, "ice_and_metal")
    metal = build_fixture_part("metal_armour_panel", color_overrides=["#5a7394", "#2f3d52", "#c4d2e0"])
    metal["layers"].append(layer(
        "noise", mask={"source": "near_part", "parts": ["IceShard"], "low": 0.15, "high": 0.85}, opacity=0.85,
        color="#e8f6ff", secondary_color="#ffffff", variation=0.14, scale=22.0, octaves=3, roughness=0.50,
        roughness_variation=0.08, metallic=0.0, height_strength=0.18,
    ))
    ice = build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])
    maps = studio_materials.generate_maps(bakes, {"MetalPlate": metal, "IceShard": ice})
    assert maps["uses_transmission"] and maps["uses_volume"] and maps["uses_emission"]
    observed = maps["parts"]["MetalPlate"]
    weights = observed["layerCoverage"][-1]
    assert 0 < weights["activeTexels"] < observed["texels"] and 0 < weights["meanWeight"] < weights["maxWeight"] <= .85
    assert observed["medianBaseColor"].startswith("#")
    field, = [row for row in observed["proximity"] if (row["source"], row["target"]) == ("part", "IceShard")]
    assert field["p10p50p90"][0] < field["p10p50p90"][2]
    x = np.where(bakes["part_id"] == 0, bakes["position_ws"][..., 0], np.nan)
    near, far = x > -0.15, x < -0.75
    assert maps["base_color_srgb"][near].mean() > maps["base_color_srgb"][far].mean() + 0.08
    assert maps["metallic"][near].mean() < maps["metallic"][far].mean() - 0.05


def test_part_names_and_tags_do_not_change_the_maps_but_the_seed_does() -> None:
    def render(name: str, **changes) -> dict:
        bakes = build_synthetic_bakes(48, "cube", part_names=[name])
        return studio_materials.generate_maps(bakes, {name: {**build_fixture_part("wood_plank"), "seed": 41, **changes}})

    first, renamed = render("a"), render("arbitrary", tags=["emissive", "glow"])
    for name in MAPS:
        np.testing.assert_array_equal(first[name], renamed[name])
    assert not np.array_equal(first["base_color_linear"], render("a", seed=42)["base_color_linear"])
