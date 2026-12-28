"""Authored plans, colour measurement and the maps generated from them."""
from __future__ import annotations

import numpy as np
import pytest

from core_daemon import material_process
from material_fixtures import build_fixture_part, build_synthetic_bakes, layer
import studio_materials


def test_proximity_only_bakes_referenced_tags_in_nested_masks():
    plan = {"a:coat": {"tags": ["Paint", "unused"], "layers": []},
            "b": {"tags": ["unused"], "layers": [{"mask": {"op": "or", "masks": [
                {"source": "near_material", "tag": "Paint"},
                {"op": "invert", "mask": {"source": "near_part", "parts": ["trim"]}}
            ]}}]}}
    assert studio_materials.collect_plan_proximity_requirements(plan, nodes=["trim"]) == ({"a:coat": {"Paint"}}, {"trim"})
    with pytest.raises(ValueError, match="Unknown near_part"):
        studio_materials.collect_plan_proximity_requirements(plan, nodes=["trim.001", "Trim"])
    plan["a:coat"]["tags"] = ["paint"]
    with pytest.raises(ValueError, match="Unknown near_material"):
        studio_materials.collect_plan_proximity_requirements(plan, nodes=["trim"])


def test_robust_lit_color_removes_painted_shadows_and_specular():
    true_colour = np.array([200, 100, 60], dtype=np.uint8)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[4:26, 4:60] = [56, 28, 17]  # painted shadow
    image[26:54, 4:60] = true_colour
    image[54:60, 4:60] = [252, 245, 240]  # painted highlight
    mask = np.zeros((64, 64), dtype=bool)
    mask[4:60, 4:60] = True

    measured = studio_materials.hex_to_srgb(studio_materials.robust_lit_color_from_region(image, mask, border_erode_px=2))
    robust_error = studio_materials.cie_delta_e(measured, true_colour / np.float32(255))
    mean_error = studio_materials.cie_delta_e(image[mask].mean(axis=0) / 255, true_colour / np.float32(255))
    assert robust_error < 3.0 and robust_error < mean_error * 0.25
    # The colour distance itself tells equal from opposite colours.
    assert studio_materials.cie_delta_e(measured, measured) < 1e-4
    assert studio_materials.cie_delta_e(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])) > 50.0


def test_validate_authored_materials_accepts_explicit_and_rejects_invalid():
    panel, strip = build_fixture_part("metal_armour_panel"), build_fixture_part("emissive_strip")
    plan = {"Wall": panel, "LightStrip": strip}
    cleaned = material_process.validate_authored_materials(plan, required_parts=["Wall", "LightStrip"])
    for name, part in plan.items():
        assert [entry["type"] for entry in cleaned[name]["layers"]] == [entry["type"] for entry in part["layers"]]

    for picked in ({"stack": "metal_armour_panel"}, {"material": "metal_bare"}):
        with pytest.raises(ValueError, match="selection by name"):
            material_process.validate_authored_materials({"Wall": picked})
    with pytest.raises(ValueError, match="Wildcard"):
        material_process.validate_authored_materials({"*": panel})
    with pytest.raises(studio_materials.MissingAuthoredMaterialsError, match="MissingPart"):
        material_process.validate_authored_materials(plan, required_parts=["Wall", "LightStrip", "MissingPart"])
    # Texturing stops too when a part of the model has no material.
    with pytest.raises(studio_materials.MissingAuthoredMaterialsError, match="IceShard"):
        studio_materials.generate_maps(build_synthetic_bakes(48, "ice_and_metal"), {"MetalPlate": panel})


def test_two_slots_require_distinct_sources_and_bind_exact_maps_by_id():
    bakes = build_synthetic_bakes(48, "cube")
    bakes["slot_id"] = np.where(np.indices(bakes["covered"].shape)[1] < 24, 7, 2)
    panel, strip = build_fixture_part("wood_plank"), build_fixture_part("emissive_strip")
    plan = {"TestPart:plate": panel, "TestPart:Plate": strip}
    for missing in (None, {}, {7: "plate"}, {7: "plate", 2: " "}):
        with pytest.raises(ValueError, match="Missing source slot"):
            studio_materials.generate_maps(bakes, {"TestPart": panel}, part_key_by_slot=missing)
    with pytest.raises(ValueError, match="Ambiguous surface ID"):
        studio_materials.generate_maps(bakes, plan, part_key_by_slot={2: "plate", 7: "plate"})
    maps = studio_materials.generate_maps(bakes, plan, part_key_by_slot={7: "plate", 2: "Plate"})
    assert set(maps["parts"]) == set(plan)
    assert all(info["texels"] == 24 * 48 for info in maps["parts"].values())
    assert maps["parts"]["TestPart:Plate"]["usesEmission"]
    assert not maps["parts"]["TestPart:plate"]["usesEmission"]
    assert maps["emission_srgb"][:, :24].max() == 0 < maps["emission_srgb"][:, 24:].max()


@pytest.mark.parametrize("issue", ["part_names", "part_axes", "covered", "slot_id"])
def test_unbound_bake_data_cannot_be_replaced_with_an_invented_surface_or_coordinate_frame(issue):
    bakes = build_synthetic_bakes(48, "cube")
    if issue in {"part_names", "part_axes"}:
        bakes[issue].clear()
    else:
        bakes[issue] = np.full_like(bakes[issue], -1 if issue == "slot_id" else False)
    with pytest.raises(ValueError, match="part ID|coordinate frame|surface samples|source slot"):
        studio_materials.generate_maps(bakes, {"TestPart": build_fixture_part("wood_plank")})


def test_opaque_maps_keep_the_authored_colour_and_unit_normals():
    bakes = build_synthetic_bakes(64, "cube")
    plan = {"TestPart": build_fixture_part("wood_plank", color_overrides=["#9b6b43", "#6e4628", "#b98a5f"])}
    maps = studio_materials.generate_maps(bakes, plan)
    assert not (maps["uses_emission"] or maps["uses_transmission"] or maps["uses_volume"])
    assert maps["transmission"] is None and maps["thickness"] is None
    assert np.allclose(maps["base_color_srgb"], studio_materials.linear_to_srgb(maps["base_color_linear"]), atol=1e-5)
    normals = maps["normal"] * 2.0 - 1.0
    assert normals[..., 2].min() > 0.04
    assert np.allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-3)
    median = np.median(maps["base_color_srgb"], axis=(0, 1))
    assert studio_materials.cie_delta_e(median, studio_materials.hex_to_srgb("#9b6b43")) < 10.0


def test_recessed_panel_grooves_are_rougher_than_raised_faces():
    panels = layer(
        "panels", color="#4f6278", secondary_color="#263140", variation=0.25, panel_size=0.28, seam_width=0.04,
        rivet_spacing=0.14, rivet_radius=0.012, sub_split=0.3, vent_chance=0.0, roughness=0.34, roughness_variation=0.16,
        metallic=0.85, height_strength=0.65,
    )
    maps = studio_materials.generate_maps(build_synthetic_bakes(96, "cube"), {"TestPart": {"layers": [panels]}})
    brightness = maps["base_color_linear"] @ [0.2126, 0.7152, 0.0722]
    groove = brightness <= np.percentile(brightness, 8.0)
    face = brightness >= np.percentile(brightness, 65.0)
    assert np.median(maps["roughness"][groove]) > np.median(maps["roughness"][face]) + 0.04


def test_transmission_darkens_with_optical_depth():
    bakes = build_synthetic_bakes(64, "cube")
    bakes["thickness"][:] = depth = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    amber = layer(
        "transmission", color="#f4dfa0", transmission=0.85, ior=1.52, thickness_scale=1.2, attenuation_color="#3d1806",
        attenuation_distance=0.45, roughness=0.12, metallic=0.0, height_strength=0.1,
    )
    colour = studio_materials.generate_maps(bakes, {"TestPart": {"layers": [amber]}})["base_color_linear"]
    assert colour[:, depth < 0.15].mean() > colour[:, depth > 0.85].mean() * 1.4
