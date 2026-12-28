"""The concept check: authored materials have to fit their crop in colour, direction and structure, and nothing else."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import material_process
from material_fixtures import build_fixture_part, build_synthetic_bakes, layer, with_tagged_point
import studio_materials

BROWN = ["#9b6b43", "#6e4628", "#b98a5f"]
ORANGE = ["#c67025", "#7c4115", "#df8c3d"]


def _render(part: dict, bakes: dict | None = None) -> np.ndarray:
    """Unlit colour of a part as an upright image: v grows upwards in the bakes, rows go down in an image."""
    bakes = with_tagged_point(bakes or build_synthetic_bakes(128, "cube"), "ice", [2., 0., 0.])
    maps = studio_materials.generate_maps(bakes, {bakes["part_names"][0]: part})
    return np.uint8(np.rint(maps["base_color_srgb"] * 255.0))[::-1]


def _planks(direction: str, palette: list[str], **first_layer) -> dict:
    part = build_fixture_part("wood_plank", color_overrides=palette)
    for entry in part["layers"][:2]:
        entry["direction"] = direction
    part["layers"][0].update(first_layer)
    return part


def _ice() -> dict:
    return build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"])


def _base(color: str, roughness: float = 0.4, metallic: float = 0.0) -> dict:
    return layer("base", color=color, roughness=roughness, metallic=metallic, height_strength=0.0)


def _check(render, crop, part: dict | None = None, **options) -> dict:
    return material_process.check_part_against_crop("Part", render, crop, authored_stack=part, **options)


def _rejected(check: dict, reason: str) -> bool:
    return not check["passed"] and not check["rawPassed"] and any(reason in line.lower() for line in check["reasons"])


def test_colour_has_to_match_the_crop() -> None:
    crop = _render(_ice())
    wood = _check(_render(_planks("along_up", BROWN)), crop)
    assert _rejected(wood, "colour mismatch") and wood["metrics"]["deltaE"] > 25.0
    ice = _check(_render(_ice()), crop)
    assert ice["passed"] and ice["rawPassed"] and ice["metrics"]["deltaE"] < 12.0, ice["reasons"]


def test_plank_direction_has_to_match_the_crop() -> None:
    crop = _render(_planks("along_horizontal", BROWN))
    turned, straight = (_planks(direction, BROWN) for direction in ("along_up", "along_horizontal"))
    wrong, right = _check(_render(turned), crop, turned), _check(_render(straight), crop, straight)
    assert _rejected(wrong, "direction mismatch") and wrong["metrics"]["orientationDiffDeg"] > 45.0
    assert right["passed"] and right["metrics"]["orientationDiffDeg"] < 15.0, right["reasons"]


def test_turned_planks_never_pass_on_a_crop_with_low_anisotropy() -> None:
    """Regression: strong brushwork over clear vertical gaps keeps the global anisotropy low."""
    crop = _render({**_planks("along_up", ORANGE, plank_width=0.24), "seed": 51681}).astype(np.float32)
    y, x = np.mgrid[0:128, 0:128].astype(np.float32)
    crop += (20.0 * np.sin(y * 0.28 + 1.2 * np.sin(x * 0.13)) + 14.0 * np.cos((x - y) * 0.22))[..., None]
    crop = np.uint8(np.clip(crop, 0, 255))
    # On a near-square panel the principal axes may come out swapped; `direction` does not depend on them.
    bakes = build_synthetic_bakes(128, "cube")
    bakes["part_axes"][0]["axes"] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]

    def check(direction: str, seed: int) -> dict:
        part = {**_planks(direction, ORANGE, plank_width=0.25), "seed": seed}
        return _check(_render(part, bakes), crop, part)

    wrong, right = check("along_horizontal", 88993), check("along_up", 31424)
    structure = wrong["metrics"]["cropStructure"]
    assert structure["anisotropy"] < 0.30 and structure["confidence"] >= 0.15 and structure["periodPx"] is not None
    assert abs(structure["dominantDirectionDeg"] - 90.0) < 12.0
    assert _rejected(wrong, "direction mismatch") and wrong["metrics"]["orientationDiffDeg"] > 70.0
    assert right["passed"] and right["metrics"]["orientationDiffDeg"] < 15.0, right["reasons"]


def test_one_stack_on_visibly_different_parts_is_rejected_despite_a_note() -> None:
    wood = _planks("along_up", BROWN)
    render = _render(wood)
    gate = material_process.evaluate_authoring_check_gate(
        {"WoodWall": wood, "IceBase": {**copy.deepcopy(wood), "intended_difference": "testing override"}},
        {"WoodWall": render, "IceBase": render},
        {"WoodWall": _render(_planks("along_horizontal", BROWN)), "IceBase": _render(_ice())},
    )
    assert gate["passed"] is False
    assert [set(error["parts"]) for error in gate["duplicateErrors"]] == [{"WoodWall", "IceBase"}]


def test_intended_difference_passes_one_part_and_is_recorded() -> None:
    note = "Director requested darker battle-scarred armour plate instead of bright frost"
    armour = {**build_fixture_part("metal_armour_panel"), "intended_difference": note}
    gate = material_process.evaluate_authoring_check_gate(
        {"ArmourPanel": armour}, {"ArmourPanel": _render(armour)}, {"ArmourPanel": _render(_ice())}
    )
    assert gate["passed"] is True
    assert gate["parts"]["ArmourPanel"]["rawPassed"] is False
    assert gate["acceptedDifferences"] == {"ArmourPanel": note}


def test_painted_light_and_shadow_do_not_reject_a_clean_material() -> None:
    height = np.linspace(0.0, 1.0, 128, endpoint=False)
    shade = np.where(height < 0.22, 2.4 - height * 4.5, np.clip(1.0 - (height - 0.62) * 2.2, 0.10, 1.0))
    lit = studio_materials.srgb_to_linear(studio_materials.hex_to_srgb("#5d6b94")) * shade[:, None, None]
    crop = np.uint8(np.rint(studio_materials.linear_to_srgb(np.broadcast_to(lit, (128, 128, 3))) * 255.0))
    armour = build_fixture_part("metal_armour_panel", color_overrides=["#5d6b94", "#3d4a6e", "#a9b7d1"])
    check = _check(_render(armour), crop, armour)
    assert check["passed"] and check["rawPassed"] and check["reasons"] == []
    assert check["metrics"]["deltaE"] < 12.0


def test_surroundings_outside_the_crop_mask_are_ignored(tmp_path: Path) -> None:
    ice = _render(_ice())
    shard = np.zeros((128, 128), dtype=bool)
    shard[24:108, 36:92] = True
    crop = np.where(shard[..., None], ice, np.uint8([24, 34, 58]))
    masked = tmp_path / "masked.png"
    Image.fromarray(studio_materials.mask_concept_crop(crop, shard)[0]).save(masked)

    unmasked = _check(ice, crop, _ice())
    assert not unmasked["passed"] and unmasked["metrics"]["deltaE"] > 20.0
    check = _check(ice, masked, _ice())
    assert check["passed"] and check["metrics"]["deltaE"] < 12.0, check["reasons"]
    assert check["metrics"]["cropMaskCoverage"] == pytest.approx(shard.mean(), abs=1e-4)


def test_single_elongated_feature_is_checked_for_its_long_axis_and_never_a_period() -> None:
    bar = build_synthetic_bakes(128, "bar", angle=80.0, aspect=6.5)
    mask = bar["covered"][::-1]
    # A pipe with a highlight along its axis: shape and coverage decide, not the kind of material.
    y, x = np.mgrid[0:128, 0:128] - 64.0
    across = y * np.cos(np.radians(80.0)) - x * np.sin(np.radians(80.0))
    crop = np.uint8([95, 105, 120] + 75 * np.clip(1.0 - (across / 10.0) ** 2, 0.0, 1.0)[..., None])
    measured = studio_materials.measure_crop_appearance(crop, mask)
    assert measured["shape"]["singleElongatedFeature"] and measured["structure"]["periodPx"] is None
    assert abs(measured["shape"]["longAxisDeg"] - 80.0) < 4.0

    pipe = {"layers": [_base(measured["measuredHex"], 0.34, 0.85)]}
    right = _check(_render(pipe, bar), crop, pipe, rendered_mask=mask, crop_mask=mask)
    assert right["passed"] and right["metrics"]["orientationDiffDeg"] < 6.0, right["reasons"]
    turned = build_synthetic_bakes(128, "bar", angle=170.0, aspect=6.5)
    wrong = _check(_render(pipe, turned), crop, pipe, rendered_mask=turned["covered"][::-1], crop_mask=mask)
    assert _rejected(wrong, "long-axis direction mismatch") and wrong["metrics"]["orientationDiffDeg"] > 75.0
    for check in (right, wrong):
        assert check["metrics"]["singleElongatedFeature"] is True and check["metrics"]["periodRatio"] is None


def test_striped_bar_is_a_pattern_and_not_a_single_feature() -> None:
    bar = build_synthetic_bakes(128, "bar", angle=14.0, aspect=5.8)
    stripes = layer(
        "stripes", color="#d8ac62", secondary_color="#454248", variation=0.04, stripe_width=0.22, duty=0.5, direction=128.0,
        weave_freq=0.0, roughness=0.45, roughness_variation=0.05, metallic=0.15, height_strength=0.08,
    )
    shape = studio_materials.measure_crop_appearance(_render({"layers": [stripes]}, bar), bar["covered"][::-1])["shape"]
    assert shape["isElongated"] is True and shape["singleElongatedFeature"] is False


def test_painted_surface_direction_counts_only_where_the_crop_has_one() -> None:
    budgets = material_process.load_material_check_budgets()
    assert budgets["directionConfidenceMin"] >= 0.45 and budgets["directionAnisotropyMin"] >= 0.25
    painted = {"layers": [layer(
        "painted_surface", image_path="grid.png", real_world_size_m=1.0, direction="along_up", height_strength=0.35,
        roughness_min=0.35, roughness_max=0.60, metallic=0.55,
    )]}

    # Panelled armour with brush noise has surface detail, but no direction.
    armour = _render(build_fixture_part("metal_armour_panel", color_overrides=["#4a66a8", "#2d4072", "#9eb4db"]))
    noise = np.random.default_rng(7).normal(0.0, 9.0, size=(128, 128, 1))
    crop = np.uint8(np.clip(armour[::-1] + noise, 0, 255))
    grid = np.full((128, 128, 3), (74, 102, 168), dtype=np.uint8)
    for line in (slice(31, 34), slice(95, 98)):
        grid[line], grid[:, line] = (36, 52, 92), (36, 52, 92)
    check = _check(grid, crop, painted)
    structure = check["metrics"]["cropStructure"]
    assert structure["confidence"] < budgets["directionConfidenceMin"]
    assert structure["anisotropy"] < budgets["directionAnisotropyMin"]
    assert check["passed"] and check["metrics"]["orientationDiffDeg"] is None, check["reasons"]

    flat = {"layers": [_base("#4a66a8", 0.40, 0.55)]}
    assert _rejected(_check(np.full_like(grid, (74, 102, 168)), crop, flat), "flat/featureless")

    planks = _render(_planks("along_horizontal", BROWN))
    assert _rejected(_check(np.rot90(planks), planks, painted), "direction mismatch")


def _glow(base: str, light: str) -> dict:
    emission = layer(
        "emission", blend="screen", color=light, strength=5.0, pattern_mode="solid", grid_scale=8.0, scanlines=0.0,
        roughness=0.12, metallic=0.0, height_strength=0.0,
    )
    return {"layers": [_base(base, 0.14), emission]}


def test_emissive_colour_is_measured_from_emission_and_unlit_base_not_the_clipped_render() -> None:
    mask = build_synthetic_bakes(128, "bar", angle=80.0, aspect=6.5)["covered"][::-1]
    blue, clipped = np.full((128, 128, 3), (190, 220, 245), np.uint8), np.full((128, 128, 3), 255, np.uint8)

    def check(part: dict, **maps) -> dict:
        return _check(clipped, blue, part, rendered_mask=mask, crop_mask=mask, **maps)

    strip = _glow("#88beef", "#bedcf5")
    authored = check(strip)
    assert authored["passed"] and authored["metrics"]["deltaE"] < 8.0, authored["reasons"]
    assert authored["metrics"]["renderedHex"] != "#ffffff"
    assert authored["metrics"]["colorSource"].startswith("emission_and_unlit_base")

    rendered = check(strip, unlit_base_rgb=np.full_like(blue, (136, 190, 239)), emission_rgb=blue, emissive_strength=5.0)
    assert rendered["passed"] and rendered["metrics"]["deltaE"] < 8.0, rendered["reasons"]
    assert rendered["metrics"]["colorSource"] == "emission_and_unlit_base_maps"
    assert rendered["metrics"]["emissionHex"] == "#bedcf5"

    red = check(_glow("#cc2222", "#ff3322"))
    assert _rejected(red, "colour mismatch") and red["metrics"]["deltaE"] > 50.0


def test_translucent_part_with_a_faint_glow_is_measured_from_the_lit_render() -> None:
    render = _render(_ice())
    check = _check(render, render, _ice(), emission_rgb=np.full_like(render, (120, 200, 245)), emissive_strength=0.4)
    assert studio_materials.is_emissive_part_stack(_ice()) is False
    assert check["passed"] and check["metrics"]["colorSource"] == "lit_render", check["reasons"]
